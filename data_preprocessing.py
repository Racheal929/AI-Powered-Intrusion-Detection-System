import pandas as pd
import numpy as np
import os
import sys

# ================= Configuration =================
RAW_DATA_FOLDER = './data/'
CLEANED_DATA_FOLDER = './data/cleaned/'
TARGET_ROWS = 300000
DATASET_INFO = {
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": {
        "rows": 225745, 
        "alias": "Friday-DDos"
    },
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": {
        "rows": 286467, 
        "alias": "Friday-PortScan"
    },
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": {
        "rows": 191033, 
        "alias": "Friday-Botnet"
    },
    "Monday-WorkingHours.pcap_ISCX.csv": {
        "rows": 529918, 
        "alias": "Monday-Benign"
    },
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": {
        "rows": 288602, 
        "alias": "Thursday-Infiltration"
    },
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": {
        "rows": 170366, 
        "alias": "Thursday-WebAttacks"
    },
    "Tuesday-WorkingHours.pcap_ISCX.csv": {
        "rows": 445909, 
        "alias": "Tuesday-BruteForce"
    },
    "Wednesday-workingHours.pcap_ISCX.csv": {
        "rows": 692703, 
        "alias": "Wednesday-DoS"
    }
}
DATASET_FILES = list(DATASET_INFO.keys())
# =========================================

def get_user_selection():
    print("\nPlease select the dataset to preprocess:")
    for i, filename in enumerate(DATASET_FILES):
        print(f"[{i+1}] {filename}")
    
    while True:
        try:
            choice = int(input(f"\nPlease enter the number (1-{len(DATASET_FILES)}): "))
            if 1 <= choice <= len(DATASET_FILES):
                return choice - 1
            else:
                print("Invalid number!")
        except ValueError:
            print("Please enter a valid integer.")

def preprocess_selected_data():
    # get user selection
    idx = get_user_selection()
    selected_file = DATASET_FILES[idx]
    
    info = DATASET_INFO[selected_file]
    alias_name = info['alias']
    original_rows = info['rows']
    
    # prepare cleaned data folder
    if not os.path.exists(CLEANED_DATA_FOLDER):
        os.makedirs(CLEANED_DATA_FOLDER)
    
    # calculate sampling fraction
    if original_rows > TARGET_ROWS:
        frac = TARGET_ROWS / original_rows
        print(f"The entire dataset is too large. It will be sampled at {frac:.2%} to retain {TARGET_ROWS} rows.")
    else:
        frac = 0.8
        print(f"The dataset has less than 300000 rows. 80% will be read.")

    # read raw data
    raw_file_path = os.path.join(RAW_DATA_FOLDER, selected_file)
    if not os.path.exists(raw_file_path):
        print(f"Error: File not found! {raw_file_path}")
        return

    print(f"Loading data...")
    try:
        df = pd.read_csv(raw_file_path, engine='python', encoding='cp1252').sample(frac=frac, random_state=42)
    except Exception as e:
        print(f"Read failure: {e}")
        return

    # data cleaning
    print("Cleaning data...")
    df.columns = df.columns.str.strip() 
    df.replace([np.inf, -np.inf], np.nan, inplace=True) 
    df.dropna(inplace=True) 

    # save cleaned data
    output_filename = f"{alias_name}.csv"
    output_path = os.path.join(CLEANED_DATA_FOLDER, output_filename)
    
    df.to_csv(output_path, index=False)
    
    print(f"\nProcessing complete! The cleaned data has been saved to: {output_path}")

if __name__ == "__main__":
    preprocess_selected_data()