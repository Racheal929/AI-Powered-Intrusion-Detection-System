import pandas as pd
import numpy as np
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import json

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, roc_auc_score, ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from collections import Counter

# ================= Configuration =================
CLEANED_DATA_FOLDER = './data/cleaned/'
RESULTS_BASE_FOLDER = './results/'
DATASET_ALIASES = [
    "Friday-DDos",
    "Friday-PortScan",
    "Friday-Botnet",
    "Monday-Benign",
    "Thursday-Infiltration",
    "Thursday-WebAttacks",
    "Tuesday-BruteForce",
    "Wednesday-DoS"
]
# ===================================================

def get_user_selection():
    print("\nPlease choose one cleaned dataset to train: ")
    
    valid_options = []
    
    for i, alias in enumerate(DATASET_ALIASES):
        expected_path = os.path.join(CLEANED_DATA_FOLDER, f"{alias}.csv")
        exists = os.path.exists(expected_path)
        status = "Ready √" if exists else "Uncleaned X"
        print(f"[{i+1}] {alias:<25} {status}")
        
        if exists:
            valid_options.append(i)
            
    
    if not valid_options:
        print("There is no cleaned data available. Please run data_preprocessing.py first!")
        sys.exit()
    
    while True:
        try:
            choice = int(input(f"\nPlease enter the number (1-{len(DATASET_ALIASES)}): "))
            idx = choice - 1
            if idx in valid_options:
                return idx
            elif 0 <= idx < len(DATASET_ALIASES):
                print("This dataset has not been preprocessed yet. Please clean the data first.")
            else:
                print("Invalid number!")
        except ValueError:
            print("Please enter a valid integer.")

def train_advanced_model():
    idx = get_user_selection()
    alias_name = DATASET_ALIASES[idx]
    version = f"{idx + 1}.0.0"
    data_path = os.path.join(CLEANED_DATA_FOLDER, f"{alias_name}.csv")
    output_dir = os.path.join(RESULTS_BASE_FOLDER, alias_name, version)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"\nChoosen dataset: {alias_name}")
    print(f"Result save to: {output_dir}")
    print("------------------------------------------------")
    print("Start model training...")
    
    print(f"    Loading data from: {data_path}...")
    df = pd.read_csv(data_path)

    # check data size
    if len(df) < 100:
        print("The dataset is too small to conduct training.")
        return
    
    # check label variety
    if len(df['Label'].unique()) < 2:
        print(f"This dataset has only one label ({df['Label'].unique()})。")
        print("The binary classification training cannot be carried out. The program will exit.")
        return

    # basic Feature Engineering
    df['Label_Binary'] = df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)
    drop_cols = ['Label', 'Label_Binary', 'Flow ID', 'Source IP', 'Destination IP', 'Timestamp']
    existing_drop_cols = [c for c in drop_cols if c in df.columns]
    
    X = df.drop(columns=existing_drop_cols)
    y = df['Label_Binary']

    # De-duplication of the correlation matrix
    print("\nDoing Feature selection (removal of highly correlated features)...")
    initial_count = X.shape[1]
    
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
    
    X = X.drop(columns=to_drop)
    print(f"    {initial_count - X.shape[1]} redundant features have been removed. Remaining: {X.shape[1]}")

    # split train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


    #SMOTE Sampling
    print("\nApplying SMOTE to handle class imbalance...")
    print(f"    Original training set distribution: {Counter(y_train)}")
    
    # initialize SMOTE
    smote = SMOTE(random_state=42)
    
    # Only oversampling was performed on the training set
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    print(f"    Resampled training set distribution: {Counter(y_train_res)}")

    # normalization
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)

    # Grid Search for best parameters
    print("\nDoing Grid Search to find the optimal parameters....")
    print("    (searching for the optimal solution. Please wait a moment)")
    
    param_grid = {
        'n_estimators': [50, 100], 
        'max_depth': [None, 10], 
        'min_samples_split': [2, 5]
    }
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=1, verbose=1)
    
    grid_search.fit(X_train_scaled, y_train_res)
    
    best_model = grid_search.best_estimator_
    print(f"    √ optimal parameter: {grid_search.best_params_}")

    # model evaluation
    print("\n--- Final evaluation results ---")
    
    start_time = time.time()
    y_pred = best_model.predict(X_test_scaled)
    end_time = time.time()
    
    acc = accuracy_score(y_test, y_pred)
    y_prob = best_model.predict_proba(X_test_scaled)[:, 1]
    auc_score = roc_auc_score(y_test, y_prob)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr = fp / (fp + tn) 
    recall = tp / (tp + fn) 
    latency = ((end_time - start_time) / len(X_test_scaled)) * 1000 

    print(f"1. Accuracy:  {acc:.4f}")
    print(f"2. Recall:    {recall:.4f}")
    print(f"3. FPR:       {fpr:.4f}")
    print(f"4. AUC Score: {auc_score:.4f}")
    print(f"5. Latency:   {latency:.4f} ms/sample")

    metrics_data = {
        "accuracy": float(acc),
        "recall": float(recall),
        "fpr": float(fpr),
        "avg_latency": float(latency),
        "auc": float(auc_score) # Optional, but good to have
    }
    
    metrics_path = os.path.join(output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics_data, f, indent=4)
        
    print(f"    √ Metrics saved to JSON: {metrics_path}")
    
    print("\nDetailed classification report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))

    # Interpretability processing
    print("\nGenerate charts and extract explanatory features...")
    
    # Generate confusion matrix graph
    plt.figure(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(best_model, X_test_scaled, y_test, 
                                          display_labels=['Benign', 'Attack'], 
                                          cmap='Blues', values_format='d')
    plt.title(f"Confusion Matrix ({alias_name})")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.close()
    
    # Top 10 most important features
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_n = 10 
    
    top_features = X.columns[indices[:top_n]].tolist()
    print(f"    The top 5 features of an attack: {top_features[:5]}")
    
    # Save the feature importance chart
    plt.figure(figsize=(10, 6))
    plt.title(f"Top 10 Feature Importances ({alias_name})")
    plt.bar(range(top_n), importances[indices[:top_n]], align="center")
    plt.xticks(range(top_n), top_features, rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'))
    plt.close()
    
    print(f"    Chart saved to: {output_dir}")

    # save all
    print("\n Saving model and files...")
    
    joblib.dump(best_model, os.path.join(output_dir, 'rf_model.pkl'))
    joblib.dump(scaler, os.path.join(output_dir, 'scaler.pkl'))
    joblib.dump(X.columns.tolist(), os.path.join(output_dir, 'model_columns.pkl'))
    joblib.dump(top_features, os.path.join(output_dir, 'top_features.pkl'))
    
    print(f"√ Training completed! All results saved to: {output_dir}")

if __name__ == "__main__":
    train_advanced_model()