# AI-Powered Intrusion Detection System (IDS)

**Course Project: SCC.252 Secure Cyber Systems Coursework**

## Project Overview

This is a machine learning-based network intrusion detection system prototype that uses the **Random Forest algorithm** to detect attacks in real-time from the CICIDS2017 network traffic dataset. The system includes a complete machine learning pipeline, a web dashboard, threat intelligence integration, and model self-adaptive updating capabilities. It is designed to demonstrate a scalable, continuously learning cybersecurity solution.

## Environment Requirements

### Core Dependencies

- **Python 3.7.8**
- **Operating System**: Windows 10/11, macOS 10.15+, or Ubuntu 18.04+

### Python Library Dependencies

``````
pandas>=1.5.0
numpy>=1.23.0
scikit-learn==1.0.2
imbalanced-lear==0.7.0
flask>=2.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.2.0
``````

## Environment setup & Quick start

1. Clone the repository

2. Create and activate a virtual environment

   ``````
   python -m venv venv
   ``````

   Windows users:

   ``````
   .\venv\Scripts\activate
   ``````

   Mac/Linux users:

   ``````
   source venv/bin/activate
   ``````

3. Install dependency packages

   ``````python
   pip install pandas numpy scikit-learn=1.0.2 imbalanced-learn=0.7.0 flask matplotlib seaborn joblib
   ``````

4. Quick start

   ``````python
   python data_preprocessing.py  # Step 1: Data Preprocessing
   python train_model.py         # Step 2: Train the model
   python app.py                 # Step 3: Launch Web Application
   python retrain.py             # Step 4: Auto-retraining
   ``````

## Script Usage Guide

1. data_preprocessing.py - Data Preprocessing Script
Interactive Steps:
  The script displays 8 dataset options
  Enter a number (1-8) to select the dataset to process
  The script automatically:
    Reads the raw CSV file
    Cleans infinite values and nulls
    Samples to approximately 300,000 rows
    Saves to data/cleaned/ directory with filename [alias].csv
Output Files
  data/cleaned/Friday-DDos.csv
  data/cleaned/Wednesday-DoS.csv
  etc. (8 datasets total)

2. train_model.py - Model Training Script
Interactive Steps:
  Displays list of cleaned datasets
  Enter number to select dataset for training (only shows cleaned ones)
  Script automatically executes:
    Feature engineering (removes highly correlated features)
    SMOTE oversampling for class imbalance
    Grid search for optimal parameters
    Model training and evaluation
    Model file saving
Output Directory
results/
  Wednesday-DoS/
    8.0.0/
      rf_model.pkl        # Trained model
      scaler.pkl          # Feature scaler
      model_columns.pkl   # Feature column names
      top_features.pkl    # Important features
      metrics.json        # Performance metrics
      confusion_matrix.png
      feature_importance.png

3. retrain.py - Automatic Retraining Script
Interactive Steps:
  Displays all available models for retraining with current performance
  Enter number to select model for retraining
  Script automatically:
    Loads old model and original data
    Retrains with larger data volume
    Compares old vs. new model performance
    Only updates model if performance doesn't degrade
Output
  Creates new version folder under results/[model_name]/
  Updates model registry
  Generates new visualizations and metric files

4. app.py - Web Application Main Program
  Model Management
    Select Model: Load pre-trained models from dropdown menu
    Performance Evaluation: View accuracy, recall, FPR, latency
    Model Switching: Support for multiple dataset-trained models
  Automated Retraining
    One-click Trigger: Click "Retrain Model" in web interface
    Safe Updates: Only deploy new model if performance doesn't degrade
    Live Update: Automatically loads new model after retraining

5. threat_intel.py - Threat Intelligence System
Workflow:
  Data Source: Reads local ti_sample.json file (or uses built-in examples)
  IP Query: Checks if an IP exists in the threat intelligence database
  Cache Optimization: Uses LRU cache for improved query performance

6. alert_system.py - Alerting System
  Alert Escalation Policy
    HIGH: Model detects attack + confidence >80% OR threat intelligence hit
    MEDIUM: Model confidence 50-80% OR model normal but TI hit
    LOW: Low risk or normal traffic
  Log Management
    Format: JSONL (one JSON record per line)
    File: alerts_log.jsonl
    Functions:
      log_alert() - Record new alerts
      read_alerts() - Read historical alerts
      calc_stats() - Calculate statistics

## Module Details

1. Data Processing Module (`data_preprocessing.py`)
   Responsible for loading and cleaning raw CICIDS2017 data, handling missing values and outliers, and generating standardized datasets for model training. Outputs cleaned CSV files to the data/cleaned/ directory.

2. Model Training Module (`train_model.py`)
   Trains a binary attack detection model using the Random Forest algorithm, implementing feature engineering, data standardization, and performance evaluation. The trained models are saved to corresponding subdirectories under results/ based on attack type.

3. Model Registry & Management (`model_registry.py`)
   Manages model versioning and deployment lifecycle

4. Automatic Retraining Module (`retrain.py`)
   Simulates continuous learning scenarios by periodically retraining models with new data and validating performance. Updates versions only when the new model performs no worse than the old one, preventing model degradation.

5. Web Application Module (`app.py`)
   Provides a Flask web interface integrating real-time attack detection, threat intelligence, and multi-model scheduling. The front-end dashboard visually displays detection results, alert levels, and system status.

6. Threat Intelligence Module (`threat_intel.py`)
   Loads a local IP blacklist database, provides IP threat level lookup and simulates malicious IP generation.

7. Alert System Module (`alert_system.py`)
   Calculates alert levels based on AI predictions and threat intelligence, logs alerts in JSON format, and provides statistical query functionality.

## Testing & Validation Results

The specific scoring criteria and corresponding running screenshots can be found in Testing `Checklist.doc`