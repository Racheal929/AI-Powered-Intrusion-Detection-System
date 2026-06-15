import pandas as pd
import numpy as np
import joblib
import os
import json
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from collections import Counter
import time
# Import shared model registry
from model_registry import MODEL_REGISTRY, update_registry


def get_available_models():
    """Get all available trained models"""
    results_dir = './results/'
    available_models = []

    # First check the MODEL_REGISTRY
    for model_name, paths in MODEL_REGISTRY.items():
        if paths:  # If there are paths in the list
            latest_path = paths[-1]  # Get the latest path
            if os.path.exists(latest_path) and os.path.exists(os.path.join(latest_path, 'rf_model.pkl')):
                available_models.append({
                    'name': model_name,
                    'latest_version': latest_path.split('/')[-2] if latest_path.endswith('/') else
                    latest_path.split('/')[-1],
                    'path': latest_path.rstrip('/'),
                    'registry_paths': paths
                })

    # Also scan the results directory for any additional models not in registry
    if not os.path.exists(results_dir):
        print("Error: results directory does not exist!")
        return available_models

    for model_name in os.listdir(results_dir):
        if model_name not in [m['name'] for m in available_models]:
            model_dir = os.path.join(results_dir, model_name)
            if os.path.isdir(model_dir):
                versions = []
                for subdir in os.listdir(model_dir):
                    if os.path.isdir(os.path.join(model_dir, subdir)):
                        if all(part.isdigit() for part in subdir.split('.')):
                            versions.append(subdir)

                if versions:
                    versions.sort(key=lambda x: [int(num) for num in x.split('.')])
                    latest_version = versions[-1]
                    model_path = os.path.join(model_dir, latest_version)
                    if os.path.exists(os.path.join(model_path, 'rf_model.pkl')):
                        available_models.append({
                            'name': model_name,
                            'latest_version': latest_version,
                            'path': model_path,
                            'registry_paths': []  # Not in registry yet
                        })

    return available_models


def select_model(available_models):
    """Let user select which model to retrain"""
    if not available_models:
        print("Error: No available models found")
        return None

    print("\nAvailable models for retraining:")
    print("-" * 70)
    for i, model_info in enumerate(available_models):
        metrics_path = os.path.join(model_info['path'], 'metrics.json')
        registry_status = "[In Registry]" if model_info.get('registry_paths') else "[Not in Registry]"
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
            acc = metrics.get('accuracy', 0)
            print(f"[{i + 1}] {model_info['name']:<25} Version: {model_info['latest_version']:<8} "
                  f"Accuracy: {acc:.4f} {registry_status}")
        else:
            print(f"[{i + 1}] {model_info['name']:<25} Version: {model_info['latest_version']:<8} "
                  f"Metrics: Unknown {registry_status}")

    print("-" * 70)

    while True:
        try:
            choice = int(input(f"\nEnter your choice (1-{len(available_models)}): "))
            if 1 <= choice <= len(available_models):
                selected = available_models[choice - 1]

                # If model is not in registry, ask if user wants to add it
                if not selected.get('registry_paths') and selected['name'] not in MODEL_REGISTRY:
                    print(f"\nModel '{selected['name']}' is not in the MODEL_REGISTRY.")
                    add_to_registry = input("Would you like to add it to the registry? (yes/no): ").lower()
                    if add_to_registry in ['yes', 'y']:
                        data_file = find_data_file(selected['name'])
                        if data_file:
                            MODEL_REGISTRY[selected['name']] = [data_file, selected['path']]
                            selected['registry_paths'] = [data_file, selected['path']]
                            print(f"Added {selected['name']} to MODEL_REGISTRY")
                        else:
                            print("Could not find data file. Model added without data file path.")
                            MODEL_REGISTRY[selected['name']] = [selected['path']]
                            selected['registry_paths'] = [selected['path']]

                return selected
            else:
                print("Error: Input out of range!")
        except ValueError:
            print("Error: Please enter a valid number!")
        except KeyboardInterrupt:
            print("\nOperation cancelled by user")
            return None


def find_data_file(model_name):
    """Find the data file for a given model name"""
    cleaned_dir = './data/cleaned/'
    possible_files = [
        f"{model_name}.csv",
        model_name.replace('-', '_') + ".csv",
        model_name.lower() + ".csv",
        model_name + "_cleaned.csv"
    ]

    for filename in possible_files:
        data_path = os.path.join(cleaned_dir, filename)
        if os.path.exists(data_path):
            return data_path

    return None


def get_next_version(base_dir):
    """Get next version number"""
    if not os.path.exists(base_dir):
        return "1.0.0"

    versions = []
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path) and all(part.isdigit() for part in item.split('.')):
            versions.append(item)

    if not versions:
        return "1.0.0"

    versions.sort(key=lambda x: [int(num) for num in x.split('.')])
    latest = versions[-1]

    parts = latest.split('.')
    if len(parts) == 3:
        parts[2] = str(int(parts[2]) + 1)
    return '.'.join(parts)


def load_large_csv_in_chunks(filepath, chunk_size=100000):
    """Load large CSV file in chunks to avoid memory errors"""
    print(f"  Reading data in chunks (chunk size: {chunk_size} rows)...")

    chunks = []
    total_rows = 0

    try:
        df_sample = pd.read_csv(filepath, nrows=1000, engine='python', encoding='cp1252')
        columns = df_sample.columns

        for chunk in pd.read_csv(filepath, chunksize=chunk_size, engine='python',
                                 encoding='cp1252', low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            chunk.replace([np.inf, -np.inf], np.nan, inplace=True)
            chunk.dropna(inplace=True)

            if len(chunk) > 0:
                chunks.append(chunk)
                total_rows += len(chunk)
                print(f"  Read {total_rows:,} rows...")

                if total_rows >= 300000:
                    print(f"  Reached maximum limit of {total_rows:,} rows")
                    break

        if chunks:
            df = pd.concat(chunks, ignore_index=True)
            print(f"Successfully loaded {len(df):,} rows")
            return df
        else:
            print("Error: Failed to load data")
            return None

    except Exception as e:
        print(f"Error loading data: {e}")
        return None


def retrain_with_full_data(target_model_name=None):
    """
    Retrain the model.
    If target_model_name is provided (string), it runs automatically for that model.
    Otherwise, it asks for user input via CLI.
    """
    print("Starting retraining process")
    print("=" * 60)

    available_models = get_available_models()

    if not available_models:
        print("Error: No trained models found. Please run train_model.py first.")
        return None

    selected_model_info = None

    if target_model_name:
        # Automatic mode: Find the requested model
        print(f"Automatic mode: searching for '{target_model_name}'...")
        for m in available_models:
            if m['name'] == target_model_name:
                selected_model_info = m
                break
        if not selected_model_info:
            print(f"Error: Model '{target_model_name}' not found.")
            return None
    else:
        # Interactive mode
        selected_model_info = select_model(available_models)

    if not selected_model_info:
        return None

    model_name = selected_model_info['name']
    old_version = selected_model_info['latest_version']
    old_model_dir = selected_model_info['path']

    print(f"\nSelected model: {model_name} (Version {old_version})")

    # Get data file path from registry if available
    data_file = None
    if selected_model_info.get('registry_paths'):
        registry_paths = selected_model_info['registry_paths']
        if len(registry_paths) > 0:
            data_file = registry_paths[0]  # First element is data file path
            print(f"Using data file from registry: {data_file}")

    # If no data file from registry, try to find it
    if not data_file or not os.path.exists(data_file):
        data_file = find_data_file(model_name)
        if data_file and os.path.exists(data_file):
            print(f"Found data file: {data_file}")
        else:
            print(f"Warning: Could not find data file for {model_name}")
            # Use the old model directory to infer data file
            if model_name in MODEL_REGISTRY and MODEL_REGISTRY[model_name]:
                data_file = MODEL_REGISTRY[model_name][0]
                print(f"Using data file from MODEL_REGISTRY: {data_file}")

    print("\nLoading old model files...")
    try:
        old_model = joblib.load(os.path.join(old_model_dir, 'rf_model.pkl'))
        old_scaler = joblib.load(os.path.join(old_model_dir, 'scaler.pkl'))
        model_columns = joblib.load(os.path.join(old_model_dir, 'model_columns.pkl'))

        metrics_file = os.path.join(old_model_dir, 'metrics.json')
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                old_metrics = json.load(f)
        else:
            old_metrics = {}

        print(f"  Model loaded successfully")
        print(f"  Number of features: {len(model_columns)}")

    except Exception as e:
        print(f"Error loading old model: {e}")
        return None

    if not data_file or not os.path.exists(data_file):
        print(f"\nError: Data file not found: {data_file}")
        print("Please check if the data file exists or update the MODEL_REGISTRY")
        return None

    print(f"\nLoading data file: {os.path.basename(data_file)}")

    if "cleaned" in data_file:
        try:
            df = pd.read_csv(data_file)
            print(f"  Loaded {len(df):,} rows directly")
        except MemoryError:
            print("  Memory warning: trying chunk loading...")
            df = load_large_csv_in_chunks(data_file)
    else:
        df = load_large_csv_in_chunks(data_file)

    if df is None or len(df) == 0:
        print("Error: Data loading failed or data is empty")
        return None

    # Data preprocessing
    if 'Label' not in df.columns:
        print("Error: Label column missing in data")
        return None

    df['Label_Binary'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

    available_columns = [col for col in model_columns if col in df.columns]
    X = df[available_columns]
    y = df['Label_Binary']

    # Splitting
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=99, stratify=y
    )

    # SMOTE
    try:
        smote = SMOTE(random_state=99)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    except Exception as e:
        print(f"Error with SMOTE: {e}")
        X_train_res, y_train_res = X_train, y_train

    # Standardization
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)

    # Training
    print(f"\nTraining new model...")
    start_time = time.time()

    try:
        new_model = RandomForestClassifier(
            n_estimators=old_model.n_estimators,
            max_depth=old_model.max_depth,
            min_samples_split=old_model.min_samples_split,
            min_samples_leaf=old_model.min_samples_leaf,
            random_state=99,
            n_jobs=-1
        )
        new_model.fit(X_train_scaled, y_train_res)
        training_time = time.time() - start_time
    except Exception as e:
        print(f"Error training model: {e}")
        return None

    # Evaluation
    y_pred = new_model.predict(X_test_scaled)
    y_prob = new_model.predict_proba(X_test_scaled)[:, 1]

    new_acc = accuracy_score(y_test, y_pred)
    new_recall = recall_score(y_test, y_pred)
    new_auc = roc_auc_score(y_test, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    new_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    print(f"  Calculating average latency...")
    latency_samples = []
    
    n_samples_for_latency = min(100, len(X_test_scaled))
    sample_indices = np.random.choice(len(X_test_scaled), n_samples_for_latency, replace=False)
    
    for idx in sample_indices:
        start_time = time.perf_counter()
        _ = new_model.predict(X_test_scaled[idx:idx+1])
        end_time = time.perf_counter()
        latency_samples.append((end_time - start_time) * 1000)
    
    avg_latency = np.mean(latency_samples) if latency_samples else 0.0
    print(f"  Average inference latency: {avg_latency:.3f} ms")

    # Determine new version path
    base_model_dir = os.path.join('./results/', model_name)
    new_version = get_next_version(base_model_dir)
    new_version_dir = os.path.join(base_model_dir, new_version)
    os.makedirs(new_version_dir, exist_ok=True)

    # Save artifacts
    try:
        joblib.dump(new_model, os.path.join(new_version_dir, 'rf_model.pkl'))
        joblib.dump(scaler, os.path.join(new_version_dir, 'scaler.pkl'))
        joblib.dump(available_columns, os.path.join(new_version_dir, 'model_columns.pkl'))

        # Calculate feature importance
        importances = new_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        top_n = min(15, len(available_columns))
        top_features = [available_columns[i] for i in indices[:top_n]]
        joblib.dump(top_features, os.path.join(new_version_dir, 'top_features.pkl'))

        new_metrics = {
            "accuracy": float(new_acc),
            "recall": float(new_recall),
            "fpr": float(new_fpr),
            "auc": float(new_auc),
            "training_time": float(training_time),
            "avg_latency": float(avg_latency),
            "previous_version": old_version,
            "model_name": model_name
        }

        with open(os.path.join(new_version_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(new_metrics, f, indent=4)

        # Generate and save confusion matrix graph
        plt.figure(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred,
            display_labels=['Benign', 'Attack'],
            cmap='Blues',
            values_format='d'
        )
        plt.title(f"Confusion Matrix ({model_name} v{new_version})")
        plt.tight_layout()
        conf_matrix_path = os.path.join(new_version_dir, 'confusion_matrix.png')
        plt.savefig(conf_matrix_path)
        plt.close()
        print(f"  Confusion matrix saved to: {conf_matrix_path}")

        # Generate and save feature importance maps
        top_n_feat = min(10, len(available_columns))  # Select the top 10 important features
        top_feature_names = [available_columns[i] for i in indices[:top_n_feat]]
        top_importances = importances[indices[:top_n_feat]]

        plt.figure(figsize=(10, 6))
        plt.bar(range(top_n_feat), top_importances, align="center")
        plt.xticks(range(top_n_feat), top_feature_names, rotation=45, ha='right')
        plt.title(f"Top 10 Feature Importances ({model_name} v{new_version})")
        plt.tight_layout()
        feat_imp_path = os.path.join(new_version_dir, 'feature_importance.png')
        plt.savefig(feat_imp_path)
        plt.close()
        print(f"  Feature importance plot saved to: {feat_imp_path}")

    except Exception as e:
        print(f"Error saving files: {e}")
        return None

    # Update shared registry
    update_registry(model_name, new_version_dir + '/')

    # Return the new path
    new_model_path = new_version_dir + '/'
    print(f"\nRetraining completed! New model at: {new_model_path}")
    return new_model_path


if __name__ == "__main__":
    retrain_with_full_data()