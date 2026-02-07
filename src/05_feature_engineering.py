import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split

# Setup paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
input_path = os.path.join(base_dir, 'data', 'train_prepared.csv')
processed_dir = os.path.join(base_dir, 'data', 'processed')
os.makedirs(processed_dir, exist_ok=True)

def engineer_features():
    print("================================================================")
    print("   PHASE 6: FEATURE ENGINEERING   ")
    print("================================================================")
    print("Loading prepared data...")
    df = pd.read_csv(input_path)

    # DEFINE COLUMNS TO ENCODE 
    cat_cols = [
        'site_id', 'site_domain', 'site_category', 
        'app_id', 'app_category', 
        'device_id', 'device_ip', 'device_model',
        'device_x_app', 'app_x_site',
        'pixel_area_bin', # Treat the bin as a category (Frequency Encode it)
        'C14', 'C17', 'C19', 'C20', 'C21'
    ]

    # FREQUENCY ENCODING 
    print("\n[1] Applying Frequency Encoding...")
    for col in cat_cols:
        if col in df.columns:
            freqs = df[col].value_counts()
            df[col + '_freq'] = df[col].map(freqs)
            df.drop(col, axis=1, inplace=True)

    # CLEAN UP & OPTIMIZATION (The Micro-Improvements)
    print("\n[2] Final Optimization...")
    
    # Drop leftover strings
    remaining_objects = df.select_dtypes(include=['object']).columns
    if len(remaining_objects) > 0:
        print(f"    Dropping object columns: {remaining_objects}")
        df.drop(remaining_objects, axis=1, inplace=True)
    
    # Handle NaNs
    df.fillna(0, inplace=True)

    # SPLIT X/y
    X = df.drop('click', axis=1)
    y = df['click']

    # OPTIMIZATION: Convert to float32 to save 50% Memory
    print("    Casting to float32 for efficiency...")
    X = X.astype(np.float32)

    # SAVE FEATURE NAMES (Critical for the App/SHAP later)
    feature_names = X.columns.tolist()
    joblib.dump(feature_names, os.path.join(processed_dir, 'feature_names.pkl'))
    print("    -> Feature names saved (Safety Net).")

    # TRAIN / TEST SPLIT 
    print("\n[3] Splitting Data (80% Train / 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"    Training Shape: {X_train.shape}")
    print(f"    Testing Shape:  {X_test.shape}")

    # --- 5. SAVE ---
    print("\n[4] Saving Processed Data (.pkl)...")
    joblib.dump(X_train, os.path.join(processed_dir, 'X_train.pkl'))
    joblib.dump(X_test,  os.path.join(processed_dir, 'X_test.pkl'))
    joblib.dump(y_train, os.path.join(processed_dir, 'y_train.pkl'))
    joblib.dump(y_test,  os.path.join(processed_dir, 'y_test.pkl'))
    
    print("    -> Success! Data is ready for Model Training.")

if __name__ == "__main__":
    engineer_features()