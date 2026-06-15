from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import random
import time
import os
import json
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, confusion_matrix, accuracy_score
from retrain import retrain_with_full_data
from threat_intel import lookup_ip, get_random_demo_ip
from alert_system import compute_alert_level, log_alert
from model_registry import MODEL_REGISTRY, update_registry

app = Flask(__name__)

# ==============================
# 1. Global Configuration & State
# ==============================
print(">>> [System Startup] Initializing...")


# Global variables
model = None
scaler = None
model_columns = None
top_features = None
df_data = pd.DataFrame()

# Track current model state
current_model_info = {
    'name': None,
    'model_dir': None,
    'dataset_path': None
}


def load_dataset(csv_path):
    """Load the dataset for the selected model"""
    global df_data
    try:
        if os.path.exists(csv_path):
            df_data = pd.read_csv(csv_path)
            if 'Label' in df_data.columns:
                if df_data['Label'].dtype == 'O':
                    df_data['Label_Binary'] = df_data['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
                else:
                    df_data['Label_Binary'] = df_data['Label']
            print(f">>> [Success] Dataset loaded from {csv_path}. {len(df_data)} records available.")
            return True
        else:
            print(f">>> [Error] Dataset not found at {csv_path}")
            df_data = pd.DataFrame()
            return False
    except Exception as e:
        print(f">>> [Error] Failed to load dataset: {e}")
        df_data = pd.DataFrame()
        return False


# --- 2. Model Management Routes ---

@app.route('/get_models', methods=['GET'])
def get_available_models():
    """Return the keys from MODEL_REGISTRY"""
    return jsonify(list(MODEL_REGISTRY.keys()))


@app.route('/select_model', methods=['POST'])
def select_model():
    """Select and load a specific model and its dataset"""
    global model, scaler, model_columns, top_features, current_model_info

    model_name = request.json.get('model_name')
    if not model_name or model_name not in MODEL_REGISTRY:
        return jsonify({'error': 'Invalid or missing model name'}), 400

    config_list = MODEL_REGISTRY[model_name]
    dataset_path = config_list[0]
    # Always pick the LAST element as the active model path
    model_dir = config_list[-1]

    if not os.path.exists(model_dir):
        return jsonify({'error': f'Model directory not found: {model_dir}'}), 404

    try:
        p_model = os.path.join(model_dir, 'rf_model.pkl')
        p_scaler = os.path.join(model_dir, 'scaler.pkl')
        p_cols = os.path.join(model_dir, 'model_columns.pkl')
        p_features = os.path.join(model_dir, 'top_features.pkl')

        if not os.path.exists(p_model):
            return jsonify({'error': f'rf_model.pkl not found in {model_dir}'}), 404

        model = joblib.load(p_model)
        scaler = joblib.load(p_scaler)
        model_columns = joblib.load(p_cols)

        if os.path.exists(p_features):
            top_features = joblib.load(p_features)
        else:
            top_features = []

        if not load_dataset(dataset_path):
            return jsonify({'error': f'Failed to load dataset: {dataset_path}'}), 404

        current_model_info['name'] = model_name
        current_model_info['model_dir'] = model_dir
        current_model_info['dataset_path'] = dataset_path

        print(f">>> [Success] Switched to '{model_name}'. Model: {model_dir}, Data: {dataset_path}")
        return jsonify({'status': 'success', 'message': f'Model {model_name} loaded successfully'})

    except Exception as e:
        print(f">>> [Error] Failed to load resources: {e}")
        model = None
        return jsonify({'error': str(e)}), 500


# --- 3. Core Business Routes ---

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/get_traffic_stream', methods=['GET'])
def get_traffic_stream():
    if model is None:
        return jsonify({'error': 'No model selected.'}), 400

    if df_data.empty:
        return jsonify({'error': 'Dataset empty or not loaded'}), 500

    try:
        sample_row = df_data.sample(1)
        features = {}
        for col in model_columns:
            val = sample_row[col].values[0] if col in sample_row.columns else 0.0
            features[col] = float(val)

        is_attack = sample_row['Label_Binary'].values[0] == 1
        malicious_prob = 0.8 if is_attack else 0.05
        fake_src_ip = get_random_demo_ip(malicious_prob=malicious_prob)

        return jsonify({
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'src_ip': fake_src_ip,
            'features': features
        })
    except Exception as e:
        print(f"Stream error: {e}")
        return jsonify({'error': 'Error generating traffic stream'}), 500


@app.route('/analyze_packet', methods=['POST'])
def analyze_packet():
    if model is None:
        return jsonify({'error': 'No model loaded'}), 400

    data = request.json
    start_time = time.time()

    try:
        input_df = pd.DataFrame([data['features']])[model_columns]
        input_scaled = scaler.transform(input_df)

        prediction = int(model.predict(input_scaled)[0])
        probability = float(model.predict_proba(input_scaled)[0][1])

        src_ip = data['src_ip']
        intel_data = lookup_ip(src_ip)
        threat_msg = intel_data['message'] if intel_data['is_malicious'] else 'None'

        alert_level, rule_reason = compute_alert_level(prediction, probability, intel_data)

        status = 'Normal'
        if alert_level == 'HIGH':
            status = 'Malicious'
        elif alert_level == 'MEDIUM':
            status = 'Suspicious'

        latency = (time.time() - start_time) * 1000

        decision_parts = []
        if top_features is not None and len(top_features) > 0:
            top_3_features = top_features[:3]
            feature_reasons = []
            for feature in top_3_features:
                if feature in data['features']:
                    val = data['features'][feature]
                    feature_reasons.append(f'{feature}: {val:.2f}')
            if feature_reasons:
                decision_parts.append(f"AI Factors[{', '.join(feature_reasons)}]")

        decision_parts.append(f"Rule[{rule_reason}]")
        decision_reason = " | ".join(decision_parts)

        alert_log = {
            'timestamp': datetime.now().isoformat(),
            'src_ip': src_ip,
            'prediction': prediction,
            'probability': probability,
            'alert_level': alert_level,
            'status': status,
            'reason': decision_reason,
            'threat_intel': intel_data
        }
        log_alert(alert_log)

        return jsonify({
            'status': status,
            'alert_level': alert_level,
            'probability': probability,
            'threat_intel': threat_msg,
            'latency_ms': round(latency, 3),
            'src_ip': src_ip,
            'decision_reason': decision_reason
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/evaluate_model', methods=['POST'])
def evaluate_model():
    if model is None:
        return jsonify({'error': 'Please select a model first.'}), 400

    model_dir = current_model_info.get('model_dir')
    if not model_dir:
        return jsonify({'error': 'Model directory information is missing.'}), 500

    metrics_path = os.path.join(model_dir, 'metrics.json')

    try:
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                metrics_data = json.load(f)

            avg_latency = metrics_data.get('avg_latency', 0)
            # Simple heuristic for ms conversion
            if avg_latency < 0.1:
                avg_latency_ms = avg_latency * 1000
            else:
                avg_latency_ms = avg_latency

            return jsonify({
                'accuracy': round(metrics_data.get('accuracy', 0), 4),
                'recall': round(metrics_data.get('recall', 0), 4),
                'fpr': round(metrics_data.get('fpr', 0), 4),
                'avg_latency_ms': round(avg_latency_ms, 3)
            })
        else:
            return jsonify({'error': f'metrics.json not found in path: {metrics_path}'}), 404

    except json.JSONDecodeError:
        return jsonify({'error': 'Failed to decode metrics.json.'}), 500
    except Exception as e:
        print(f"Evaluation Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/retrain_model', methods=['POST'])
def retrain_model():
    global model, scaler, model_columns, top_features, current_model_info

    if model is None or not current_model_info['name']:
        return jsonify({'error': 'Please select a model to retrain.'}), 400

    target_model_name = current_model_info['name']
    print(f'>>> [System] Starting Retraining Process for {target_model_name}...')

    try:
        # 1. Call the retraining function with the specific model name
        new_model_path = retrain_with_full_data(target_model_name=target_model_name)

        if not new_model_path or not os.path.exists(new_model_path):
            return jsonify({'error': 'Retraining failed or did not return a valid path.'}), 500

        print(f">>> [System] Retraining finished. New path: {new_model_path}")

        # 2. Update Registry
        update_registry(target_model_name, new_model_path)
        print(f">>> [System] Registry updated for {target_model_name}.")

        # 3. Update Current State
        current_model_info['model_dir'] = new_model_path

        # 4. Reload Model immediately
        p_model = os.path.join(new_model_path, 'rf_model.pkl')
        p_scaler = os.path.join(new_model_path, 'scaler.pkl')
        p_cols = os.path.join(new_model_path, 'model_columns.pkl')
        p_features = os.path.join(new_model_path, 'top_features.pkl')

        model = joblib.load(p_model)
        scaler = joblib.load(p_scaler)
        model_columns = joblib.load(p_cols)

        if os.path.exists(p_features):
            top_features = joblib.load(p_features)
        else:
            top_features = []

        print(">>> [System] New model reloaded successfully.")

        # Get new metrics for response
        metrics_path = os.path.join(new_model_path, 'metrics.json')
        new_acc = 0
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                m = json.load(f)
                new_acc = m.get('accuracy', 0)

        return jsonify({
            'status': 'success',
            'message': f'Model retrained to version {new_model_path} and reloaded.',
            'new_accuracy': round(new_acc, 4),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })

    except Exception as e:
        print(f'Retrain error: {e}')
        # Log stack trace
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=9000)