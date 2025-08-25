import os
import json
import logging
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import tempfile
import gc

import numpy as np
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, origins="*", methods=["GET", "POST", "DELETE", "OPTIONS"], allow_headers=["Content-Type", "Authorization"], supports_credentials=True)
executor = ThreadPoolExecutor(max_workers=1)

# Model Manager
class SimpleModelManager:
    def __init__(self):
        self._lock = threading.RLock()
        self.ml_model = None
        self.ml_label_encoder = None
        self.markov_chain_model = defaultdict(lambda: defaultdict(int))
        self.is_initialized = False
        self.is_training = False
        self.last_training_time = 0
        self.temp_dir = tempfile.gettempdir()
        self.MODEL_FILE = os.path.join(self.temp_dir, 'baccarat_model.joblib')
        self.ENCODER_FILE = os.path.join(self.temp_dir, 'encoder.joblib')
    def set_training_status(self, status):
        with self._lock:
            self.is_training = status
            if status:
                self.last_training_time = time.time()
    def get_training_status(self):
        with self._lock:
            return self.is_training
    def should_skip_training(self, min_interval=60):
        with self._lock:
            return (time.time() - self.last_training_time) < min_interval

model_manager = SimpleModelManager()

LOOK_BACK = 5
MARKOV_LOOK_BACK = 2
MIN_TRAINING_DATA = 20
MAX_HISTORY_SIZE = 3000
LONG_RUN_THRESHOLD = 5
TREND_FOLLOW_START_THRESHOLD = 3

class GameHistory:
    def __init__(self, max_size=MAX_HISTORY_SIZE):
        self._history = []
        self._lock = threading.RLock()
        self._max_size = max_size
    def get_history(self):
        with self._lock:
            return self._history.copy()
    def set_history(self, new_history):
        with self._lock:
            if len(new_history) > self._max_size:
                self._history = new_history[-self._max_size:]
                logger.warning(f"History truncated to {self._max_size} records")
            else:
                self._history = new_history.copy()
    def clear_history(self):
        with self._lock:
            self._history = []
    def size(self):
        with self._lock:
            return len(self._history)

game_history = GameHistory()

def handle_errors(f):
    def decorated_function(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except ValueError as e:
            logger.warning(f"Validation error in {f.__name__}: {e}")
            return jsonify({"error": f"Invalid input: {str(e)}"}), 400
        except Exception as e:
            logger.error(f"Server error in {f.__name__}: {e}")
            return jsonify({"error": "Internal server error"}), 500
    decorated_function.__name__ = f.__name__
    return decorated_function

def update_markov_chain(history_data):
    with model_manager._lock:
        model_manager.markov_chain_model = defaultdict(lambda: defaultdict(int))
        if len(history_data) < MARKOV_LOOK_BACK + 1:
            return
        for i in range(len(history_data) - MARKOV_LOOK_BACK):
            current_state = tuple(history_data[i : i + MARKOV_LOOK_BACK])
            next_state = history_data[i + MARKOV_LOOK_BACK]
            model_manager.markov_chain_model[current_state][next_state] += 1

def predict_markov_chain(history_slice):
    if len(history_slice) < MARKOV_LOOK_BACK:
        return {'B': 1/3, 'P': 1/3, 'T': 1/3}
    current_state = tuple(history_slice[-MARKOV_LOOK_BACK:])
    with model_manager._lock:
        if current_state not in model_manager.markov_chain_model:
            return {'B': 1/3, 'P': 1/3, 'T': 1/3}
        transitions = model_manager.markov_chain_model[current_state]
        total_transitions = sum(transitions.values())
        if total_transitions == 0:
            return {'B': 1/3, 'P': 1/3, 'T': 1/3}
        probabilities = {outcome: count / total_transitions for outcome, count in transitions.items()}
        for outcome in ['B', 'P', 'T']:
            if outcome not in probabilities:
                probabilities[outcome] = 0.0
        return probabilities

def get_run_trends(history_data):
    trends = {
        'current_run_type': None,
        'current_run_length': 0,
        'last_breakpoint_type': None,
        'last_breakpoint_length': 0,
        'is_long_run_breakpoint': False
    }
    if not history_data:
        return trends
    current_run_type = history_data[-1]
    current_run_length = 0
    for i in range(len(history_data) - 1, -1, -1):
        if history_data[i] == current_run_type:
            current_run_length += 1
        else:
            break
    trends['current_run_type'] = current_run_type
    trends['current_run_length'] = current_run_length
    if len(history_data) > current_run_length:
        prev_result_index = len(history_data) - current_run_length - 1
        prev_run_type = history_data[prev_result_index]
        prev_run_length = 0
        for i in range(prev_result_index, -1, -1):
            if history_data[i] == prev_run_type:
                prev_run_length += 1
            else:
                break
        trends['last_breakpoint_type'] = prev_run_type
        trends['last_breakpoint_length'] = prev_run_length
        if prev_run_length >= LONG_RUN_THRESHOLD:
            trends['is_long_run_breakpoint'] = True
    return trends

def encode_result_for_ml(result):
    if result == 'B':
        return 0
    elif result == 'P':
        return 1
    elif result == 'T':
        return 2
    return 0

def get_simple_features(history_data):
    if len(history_data) < LOOK_BACK:
        return None
    features = []
    recent = history_data[-LOOK_BACK:]
    for result in recent:
        features.append(encode_result_for_ml(result))
    total_len = len(history_data)
    features.append(history_data.count('B') / total_len)
    features.append(history_data.count('P') / total_len)
    features.append(history_data.count('T') / total_len)
    if history_data:
        current = history_data[-1]
        streak = 1
        for i in range(1, min(len(history_data), 10)):
            if history_data[-i-1] == current:
                streak += 1
            else:
                break
        features.append(streak)
    else:
        features.append(0)
    run_trends = get_run_trends(history_data)
    features.append(run_trends['current_run_length'])
    features.append(1 if run_trends['current_run_type'] == 'B' else (0 if run_trends['current_run_type'] == 'P' else -1))
    features.append(run_trends['last_breakpoint_length'])
    features.append(1 if run_trends['last_breakpoint_type'] == 'B' else (0 if run_trends['last_breakpoint_type'] == 'P' else -1))
    features.append(1 if run_trends['is_long_run_breakpoint'] else 0)
    return np.array(features)

def prepare_training_data(history_data):
    X_features = []
    y = []
    if len(history_data) < MIN_TRAINING_DATA:
        return np.array([]), np.array([])
    min_context_for_features = LOOK_BACK + 1
    for i in range(min_context_for_features, len(history_data)):
        context = history_data[:i]
        features = get_simple_features(context)
        if features is not None and len(features) == 13:
            X_features.append(features)
            y.append(encode_result_for_ml(history_data[i]))
        else:
            logger.warning(f"Skipping training data point at index {i} due to incomplete features. Feature length: {len(features) if features is not None else 'None'}")
    return np.array(X_features), np.array(y)

def train_simple_model(history_data):
    X_features, y_labels = prepare_training_data(history_data)
    if len(X_features) == 0:
        logger.warning("No sufficient training data available for ML model.")
        return False, "No sufficient training data available"
    try:
        with model_manager._lock:
            model_manager.ml_model = RandomForestClassifier(
                n_estimators=30,
                max_depth=5,
                random_state=42,
                n_jobs=1
            )
            model_manager.ml_model.fit(X_features, y_labels)
            if model_manager.ml_label_encoder is None:
                model_manager.ml_label_encoder = LabelEncoder()
                model_manager.ml_label_encoder.fit(['B', 'P', 'T'])
            try:
                joblib.dump(model_manager.ml_model, model_manager.MODEL_FILE)
                joblib.dump(model_manager.ml_label_encoder, model_manager.ENCODER_FILE)
                logger.info("Model saved successfully")
            except Exception as e:
                logger.warning(f"Could not save model: {e}")
            model_manager.is_initialized = True
            gc.collect()
            return True, "Model trained successfully"
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return False, f"Training failed: {str(e)}"

def load_simple_models():
    try:
        if os.path.exists(model_manager.MODEL_FILE):
            model_manager.ml_model = joblib.load(model_manager.MODEL_FILE)
            logger.info("Model loaded successfully")
        if os.path.exists(model_manager.ENCODER_FILE):
            model_manager.ml_label_encoder = joblib.load(model_manager.ENCODER_FILE)
        else:
            model_manager.ml_label_encoder = LabelEncoder()
            model_manager.ml_label_encoder.fit(['B', 'P', 'T'])
        model_manager.is_initialized = model_manager.ml_model is not None
        return model_manager.is_initialized
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        model_manager.ml_label_encoder = LabelEncoder()
        model_manager.ml_label_encoder.fit(['B', 'P', 'T'])
        return False

def predict_next_outcome(history_data):
    if not model_manager.is_initialized:
        load_simple_models()
    if not history_data:
        return {
            "prediction": "OBSERVE",
            "probabilities": {'B': 1/3, 'P': 1/3, 'T': 1/3},
            "confidence": 1/3,
            "source": "no_data"
        }
    results = {}
    if len(history_data) >= MARKOV_LOOK_BACK:
        markov_probs = predict_markov_chain(history_data)
        markov_pred = max(markov_probs, key=markov_probs.get)
        results['markov'] = {
            "prediction": markov_pred,
            "probabilities": markov_probs,
            "confidence": markov_probs[markov_pred],
            "source": "markov"
        }
    if (model_manager.ml_model is not None and len(history_data) >= MIN_TRAINING_DATA):
        try:
            features = get_simple_features(history_data)
            if features is not None and len(features) == 13:
                with model_manager._lock:
                    probas = model_manager.ml_model.predict_proba([features])[0]
                    pred_idx = np.argmax(probas)
                    outcome_map = {idx: label for label, idx in zip(model_manager.ml_label_encoder.classes_, model_manager.ml_label_encoder.transform(model_manager.ml_label_encoder.classes_))}
                    ml_pred = outcome_map.get(pred_idx, 'OBSERVE')
                    ml_prob_dict = {outcome_map.get(i, 'UNKNOWN'): float(probas[i]) if i < len(probas) else 0.0 for i in range(len(probas))}
                    results['ml'] = {
                        "prediction": ml_pred,
                        "probabilities": ml_prob_dict,
                        "confidence": float(probas[pred_idx]),
                        "source": "ml"
                    }
            else:
                logger.warning(f"ML prediction skipped due to incomplete features. Feature length: {len(features) if features is not None else 'None'}")
        except Exception as e:
            logger.error(f"ML prediction error: {e}")
    run_trends = get_run_trends(history_data)
    if run_trends['is_long_run_breakpoint'] and run_trends['current_run_length'] == 1:
        logger.info(f"Detected long run breakpoint for {run_trends['last_breakpoint_type']} (length {run_trends['last_breakpoint_length']}). Suggesting OBSERVE.")
        return {
            "prediction": "OBSERVE",
            "probabilities": {'B': 1/3, 'P': 1/3, 'T': 1/3},
            "confidence": 0.35,
            "source": "strategic_observe_breakpoint",
            "trend_info": run_trends
        }
    if run_trends['current_run_length'] >= TREND_FOLLOW_START_THRESHOLD and run_trends['current_run_length'] < LONG_RUN_THRESHOLD:
        main_pred_result = None
        main_pred_confidence = 0
        source_model_used = "trend_follow_no_ai_match"
        if 'ml' in results and results['ml']['prediction'] == run_trends['current_run_type']:
            main_pred_result = results['ml']['prediction']
            main_pred_confidence = results['ml']['confidence']
            source_model_used = "ml_plus_trend"
        elif 'markov' in results and results['markov']['prediction'] == run_trends['current_run_type']:
            main_pred_result = results['markov']['prediction']
            main_pred_confidence = results['markov']['confidence']
            source_model_used = "markov_plus_trend"
        if main_pred_result and main_pred_confidence > 0.4:
            return {
                "prediction": main_pred_result,
                "probabilities": results.get('ml', results.get('markov', {'probabilities': {'B': 1/3, 'P': 1/3, 'T': 1/3}}))['probabilities'],
                "confidence": main_pred_confidence * 1.1,
                "source": source_model_used + "_strong_follow",
                "trend_info": run_trends
            }
        else:
            return {
                "prediction": run_trends['current_run_type'],
                "probabilities": {'B': 1/3, 'P': 1/3, 'T': 1/3},
                "confidence": 0.38,
                "source": source_model_used,
                "trend_info": run_trends
            }
    if run_trends['current_run_length'] >= LONG_RUN_THRESHOLD:
        opposite_pred_type = 'P' if run_trends['current_run_type'] == 'B' else ('B' if run_trends['current_run_type'] == 'P' else None)
        if opposite_pred_type:
            ml_opposite_confidence = results.get('ml', {}).get('probabilities', {}).get(opposite_pred_type, 0)
            markov_opposite_confidence = results.get('markov', {}).get('probabilities', {}).get(opposite_pred_type, 0)
            BREAKPOINT_ANTICIPATION_CONFIDENCE = 0.35
            if ml_opposite_confidence > BREAKPOINT_ANTICIPATION_CONFIDENCE or markov_opposite_confidence > BREAKPOINT_ANTICIPATION_CONFIDENCE:
                if ml_opposite_confidence > markov_opposite_confidence:
                    return {
                        "prediction": opposite_pred_type,
                        "probabilities": results.get('ml', {}).get('probabilities', {'B': 1/3, 'P': 1/3, 'T': 1/3}),
                        "confidence": ml_opposite_confidence * 0.9,
                        "source": "ml_anticipate_breakpoint",
                        "trend_info": run_trends
                    }
                else:
                    return {
                        "prediction": opposite_pred_type,
                        "probabilities": results.get('markov', {}).get('probabilities', {'B': 1/3, 'P': 1/3, 'T': 1/3}),
                        "confidence": markov_opposite_confidence * 0.9,
                        "source": "markov_anticipate_breakpoint",
                        "trend_info": run_trends
                    }
        return {
            "prediction": "OBSERVE",
            "probabilities": {'B': 1/3, 'P': 1/3, 'T': 1/3},
            "confidence": 0.30,
            "source": "long_run_no_clear_breakpoint_signal",
            "trend_info": run_trends
        }
    DEFAULT_PREDICT_CONFIDENCE_THRESHOLD = 0.38
    if 'ml' in results and results['ml']['confidence'] > DEFAULT_PREDICT_CONFIDENCE_THRESHOLD:
        return results['ml']
    elif 'markov' in results and results['markov']['confidence'] > DEFAULT_PREDICT_CONFIDENCE_THRESHOLD:
        return results['markov']
    else:
        return {
            "prediction": "OBSERVE",
            "probabilities": {'B': 1/3, 'P': 1/3, 'T': 1/3},
            "confidence": 0.30,
            "source": "low_confidence_default_observe"
        }

def validate_history_data(data):
    validated_history = []
    if isinstance(data, dict):
        history = data.get('history', [])
        if not isinstance(history, list):
            raise ValueError("History must be an array within the JSON object.")
    elif isinstance(data, list):
        history = data
    else:
        raise ValueError("Input data must be a JSON object with 'history' key or a JSON array.")
    valid_outcomes = {'B', 'P', 'T'}
    for item in history:
        if not isinstance(item, str):
            raise ValueError(f"Invalid outcome type: {type(item)}. Expected string 'B', 'P', or 'T'.")
        item_upper = item.upper()
        if item_upper not in valid_outcomes:
            raise ValueError(f"Invalid outcome: '{item}'. Expected 'B', 'P', or 'T'.")
        validated_history.append(item_upper)
    return validated_history

def analyze_pattern(history):
    if not history or len(history) < 2:
        return "目前牌路資料不足，暫無明顯規律。"
    result = []
    curr_type = history[-1]
    curr_length = 1
    for i in range(len(history)-2, -1, -1):
        if history[i] == curr_type:
            curr_length += 1
        else:
            break
    if curr_length >= 4:
        result.append(f"{curr_type}長龍！已連開{curr_length}局。")
    elif curr_length == 3:
        result.append(f"{curr_type}三連！長龍有望。")
    if curr_length >= 3 and len(history) > curr_length:
        prev_type = history[-curr_length-1]
        prev_length = 1
        for i in range(len(history)-curr_length-2, -1, -1):
            if history[i] == prev_type:
                prev_length += 1
            else:
                break
        if prev_length >= 4 and prev_type != curr_type:
            result.append(f"{prev_type}長龍被{curr_type}斷纜！")
    if len(history) >= 4:
        last4 = ''.join(history[-4:])
        if last4 == 'BPBP' or last4 == 'PBPB':
            result.append("單跳路！規律性強。")
        elif len(history) >= 3 and ''.join(history[-3:]) in ('BPB', 'PBP'):
            result.append("單跳路趨勢，留意！")
    if len(history) >= 4:
        last4 = history[-4:]
        if last4[0]==last4[1] and last4[2]==last4[3] and last4[0]!=last4[2]:
            result.append("兩莊兩閒路！（連續兩局同結果後換）")
        elif len(history) >= 6 and history[-6:-4]==history[-4:-2]==history[-2:]:
            result.append("大路現兩莊兩閒模式！")
    tie_count = history.count('T')
    if tie_count > 0:
        last_tie = len(history) - 1 - history[::-1].index('T') if 'T' in history else None
        if last_tie == len(history)-1:
            result.append("最新一局為和局，需觀察後續走向。")
        elif last_tie >= 0 and len(history)-1-last_tie < 5:
            result.append("近期有和局，影響牌路。")
        elif tie_count >= 3:
            result.append(f"和局頻率偏高：{tie_count}次。")
    for win_type in ('B', 'P'):
        recent5 = history[-5:]
        if recent5.count(win_type) == 5:
            result.append(f"最近5局全為{win_type}，極端單邊走勢。")
        elif recent5.count(win_type) == 4:
            result.append(f"最近5局{win_type}佔4局，強烈偏向。")
        recent10 = history[-10:]
        if len(recent10) == 10 and recent10.count(win_type) >= 7:
            result.append(f"最近10局{win_type}佔{recent10.count(win_type)}局，明顯偏向。")
    reverse_jump = 0
    for i in range(1,len(history)):
        if history[i] != history[i-1]:
            reverse_jump += 1
    if reverse_jump >= len(history)//2 and len(history) > 8:
        result.append("近期走勢頻繁反向，屬於跳躍路。")
    return "<br>".join(result) if result else "目前牌路變化中，尚無明顯規律。"

# ----------------- 騙路偵測條件 -----------------
def detect_cheat_road(history):
    tips = []
    N = len(history)
    if N < 5:
        return tips
    # 假龍騙路：連2~3同邊後反向
    if N >= 5:
        last3 = history[-3:]
        last4 = history[-4:]
        last5 = history[-5:]
        # 2連+反向
        if last3[0] == last3[1] and last3[1] != last3[2]:
            if N >= 4 and history[-4] != last3[0] and history[-4] != last3[2]:
                tips.append("疑似假龍騙路：連2後反跳。")
        # 3連+反向
        if last4[0] == last4[1] == last4[2] and last4[2] != last4[3]:
            tips.append("疑似假龍騙路：連3後反跳。")
        # 多次2連：B B P P B B P P
        if N >= 8 and all(history[i] == history[i+1] for i in range(N-8, N-1, 2)) and len(set(history[N-8:N])) > 1:
            tips.append("連續2連反覆，疑似騙路。")
    # 假跳判斷：單跳路突破
    if N >= 6:
        # 例如 B P B P B B
        if history[-4:-2] == ['B', 'P'] and history[-2:] == ['B', 'B']:
            tips.append("單跳路突破，疑似騙路。")
        if history[-4:-2] == ['P', 'B'] and history[-2:] == ['P', 'P']:
            tips.append("單跳路突破，疑似騙路。")
    # 誘導反向：連續幾局同邊，突然反向，再回原本邊
    if N >= 6:
        if history[-6:-4][0] == history[-6:-4][1] and history[-4:-2][0] != history[-6:-4][0] and history[-2] == history[-6:-4][0]:
            tips.append("誘導反向騙路：假斷龍後又回原邊。")
    return tips
# ------------------------------------------------

def generate_big_road(history):
    grid = []
    col = 0
    last = None
    for result in history:
        if result == 'T':  # 和局不記入大路
            continue
        if last is None:
            grid.append([result])
            last = result
            continue
        if result == last:
            if len(grid[col]) < 6:  # 大路最多6行
                grid[col].append(result)
            else:
                col += 1
                grid.append([result])
            last = result
        else:
            col += 1
            grid.append([result])
            last = result
    return grid

@app.route('/')
@handle_errors
def home():
    return jsonify({
        "message": "Baccarat Prediction API (Koyeb Optimized)",
        "status": "running",
        "version": "2.2 (Proactive Trend Analysis + Big Road + CheatRoadDetection)"
    })

@app.route('/predict', methods=['POST'])
@handle_errors
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Please provide JSON data"}), 400
    history = validate_history_data(data)
    result = predict_next_outcome(history)
    return jsonify(result)

@app.route('/api/history', methods=['GET', 'POST', 'DELETE'])
@handle_errors
def handle_history_api():
    if request.method == 'POST':
        data = request.get_json()
        if not data:
            return jsonify({"error": "Please provide JSON data"}), 400
        try:
            history_data = validate_history_data(data)
        except ValueError as e:
            logger.warning(f"History API validation error: {e}")
            return jsonify({"error": f"Invalid history data: {str(e)}"}), 400
        game_history.set_history(history_data)
        if (len(history_data) >= MIN_TRAINING_DATA and not model_manager.should_skip_training() and not model_manager.get_training_status()):
            def async_train():
                try:
                    model_manager.set_training_status(True)
                    success, message = train_simple_model(history_data)
                    logger.info(f"Async training: {message}")
                except Exception as e:
                    logger.error(f"Async training failed: {e}")
                finally:
                    model_manager.set_training_status(False)
            executor.submit(async_train)
        update_markov_chain(history_data)
        return jsonify({
            "message": "History saved successfully",
            "records": len(history_data)
        }), 200
    elif request.method == 'GET':
        return jsonify(game_history.get_history()), 200
    elif request.method == 'DELETE':
        game_history.clear_history()
        model_manager.is_initialized = False
        return jsonify({"message": "History cleared successfully"}), 200

@app.route('/status', methods=['GET'])
@handle_errors
def status():
    return jsonify({
        "model_loaded": model_manager.ml_model is not None,
        "encoder_loaded": model_manager.ml_label_encoder is not None,
        "current_history_length": game_history.size(),
        "is_initialized": model_manager.is_initialized,
        "is_training": model_manager.get_training_status(),
        "memory_optimized": True,
        "version": "2.2 (Proactive Trend Analysis + Big Road + CheatRoadDetection)"
    })

@app.route('/train', methods=['POST'])
@handle_errors
def train_model_endpoint():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Please provide JSON data"}), 400
    history = validate_history_data(data)
    success, message = train_simple_model(history)
    if success:
        return jsonify({"message": message}), 200
    else:
        return jsonify({"error": message}), 400

@app.route('/recommendation', methods=['POST'])
@handle_errors
def get_recommendation():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Please provide JSON data"}), 400
    history = validate_history_data(data)
    result = predict_next_outcome(history)
    prediction = result["prediction"]
    confidence = result["confidence"]
    source_model = result["source"]
    trend_info = result.get("trend_info", {})
    CONFIDENCE_THRESHOLD_LIGHT_BET = 0.40
    CONFIDENCE_THRESHOLD_VERY_LIGHT_BET = 0.35
    CONFIDENCE_THRESHOLD_OBSERVE_LOW_CONFIDENCE = 0.30
    current_pred_chinese = "莊" if prediction == 'B' else ("閒" if prediction == 'P' else "和")
    recommendation_text = ""
    bet_amount_text = ""
    pattern_analysis = analyze_pattern(history)
    cheat_tips = detect_cheat_road(history)
    big_road = generate_big_road(history)
    # 先判斷有無騙路
    if cheat_tips:
        recommendation_text = "偵測到騙路型態，建議觀望或極小下注！<br>" + "<br>".join(cheat_tips)
        bet_amount_text = "No bet / Very Small (Risk)"
    elif source_model == "strategic_observe_breakpoint":
        last_breakpoint_type = trend_info.get('last_breakpoint_type')
        reverse_bet_direction_chinese = None
        reverse_bet_direction_english = None
        if last_breakpoint_type == 'B':
            reverse_bet_direction_chinese = '閒'
            reverse_bet_direction_english = 'P'
        elif last_breakpoint_type == 'P':
            reverse_bet_direction_chinese = '莊'
            reverse_bet_direction_english = 'B'
        if reverse_bet_direction_chinese:
            recommendation_text = f"長龍斷點！前長龍為 {last_breakpoint_type}，建議觀望，可考慮反押 {reverse_bet_direction_chinese} ({reverse_bet_direction_english})。"
            bet_amount_text = "No bet / Very Small"
        else:
            recommendation_text = "長龍斷點！趨勢不明，建議觀望。"
            bet_amount_text = "No bet"
    elif "trend_follow" in source_model:
        current_run_length = trend_info.get('current_run_length', 0)
        if "strong_follow" in source_model:
            recommendation_text = f"趨勢強勁！建議跟隨 {current_pred_chinese} ({prediction})，已連開 {current_run_length} 局。"
            bet_amount_text = "Small"
        else:
            recommendation_text = f"趨勢正在形成！建議輕微跟隨 {current_pred_chinese} ({prediction})，已連開 {current_run_length} 局。"
            bet_amount_text = "Very Small"
    elif "anticipate_breakpoint" in source_model:
        opposite_bet_direction_chinese = "莊" if prediction == 'B' else ("閒" if prediction == 'P' else "")
        opposite_bet_direction_english = prediction
        long_run_type = trend_info.get('current_run_type')
        long_run_length = trend_info.get('current_run_length', 0)
        if opposite_bet_direction_chinese:
            recommendation_text = f"長龍 ({long_run_type} 已連開 {long_run_length} 局) 可能斷纜！建議輕微反押 {opposite_bet_direction_chinese} ({opposite_bet_direction_english})。"
            bet_amount_text = "Very Small (Risk)"
        else:
            recommendation_text = f"長龍 ({long_run_type} 已連開 {long_run_length} 局) 可能斷纜，但趨勢不明。建議觀望。"
            bet_amount_text = "No bet"
    elif source_model == "long_run_no_clear_breakpoint_signal":
        long_run_type = trend_info.get('current_run_type')
        long_run_length = trend_info.get('current_run_length', 0)
        recommendation_text = f"長龍 ({long_run_type} 已連開 {long_run_length} 局) 延續中，但無明確反向信號。建議觀望。"
        bet_amount_text = "No bet"
    elif prediction == "OBSERVE":
        if source_model == "low_confidence_default_observe":
            recommendation_text = "AI 信心度不足，建議觀望。"
        else:
            recommendation_text = "目前趨勢不明顯，建議觀望。"
        bet_amount_text = "No bet"
    elif confidence < CONFIDENCE_THRESHOLD_OBSERVE_LOW_CONFIDENCE:
        recommendation_text = "AI 信心度極低，建議觀望。"
        bet_amount_text = "No bet"
    elif confidence < CONFIDENCE_THRESHOLD_LIGHT_BET:
        recommendation_text = f"AI 信心度一般，可考慮輕微下注 {current_pred_chinese} ({prediction})。"
        bet_amount_text = "Very Small"
    else:
        recommendation_text = f"AI 建議下注 {current_pred_chinese} ({prediction})。"
        bet_amount_text = "Small"
    return jsonify({
        "prediction": prediction,
        "probabilities": result["probabilities"],
        "confidence": confidence,
        "recommendation": recommendation_text,
        "bet_amount": bet_amount_text,
        "cheat_tips": cheat_tips,
        "source_model": source_model,
        "pattern_analysis": pattern_analysis,
        "big_road": big_road
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy", "timestamp": time.time()}), 200

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Resource not found"}), 404

import atexit
def cleanup():
    executor.shutdown(wait=False)
atexit.register(cleanup)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(
        host='0.0.0.0',
        port=port,
        debug=False,
        threaded=True
    )