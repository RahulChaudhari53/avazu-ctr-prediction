import pandas as pd
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss, classification_report

# Setup paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
processed_dir = os.path.join(base_dir, 'data', 'processed')
models_dir = os.path.join(base_dir, 'models')
os.makedirs(models_dir, exist_ok=True)

def train_baseline():
    print("================================================================")
    print("   PHASE 7a: BASELINE MODEL TRAINING (LOGISTIC REGRESSION)")
    print("================================================================")
    
    print("Loading training data (764k rows)...")
    X_train = joblib.load(os.path.join(processed_dir, 'X_train.pkl'))
    y_train = joblib.load(os.path.join(processed_dir, 'y_train.pkl'))
    X_test = joblib.load(os.path.join(processed_dir, 'X_test.pkl'))
    y_test = joblib.load(os.path.join(processed_dir, 'y_test.pkl'))

    # --- 1. MODEL PIPELINE ---
    # Thesis Note: Linear models requires Scaling (StandardScaler) 
    # to treat all features (0-23 hours vs 0-5000 frequencies) equally.
    print("\n[1] Initializing Pipeline (Scaler + LogReg)...")
    
    # class_weight='balanced': Crucial because only 17% click. 
    # This tells the model to pay 5x more attention to clicks.
    pipeline = make_pipeline(
        StandardScaler(), 
        LogisticRegression(
            solver='saga',      # Efficient for large datasets
            max_iter=1000,      # Allow time to converge
            class_weight='balanced', 
            random_state=42,
            n_jobs=-1           # Use all CPU cores
        )
    )

    # --- 2. TRAINING ---
    print("[2] Training Model (This measures linear relationships)...")
    pipeline.fit(X_train, y_train)

    # --- 3. EVALUATION ---
    print("\n[3] EVALUATION (Test Set)")
    y_pred_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    auc = roc_auc_score(y_test, y_pred_prob)
    loss = log_loss(y_test, y_pred_prob)

    print(f"    AUC Score: {auc:.4f} (Benchmark)")
    print(f"    Log Loss:  {loss:.4f}")
    
    print("\n    Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Click', 'Click']))

    # --- 4. SAVE ---
    print("[4] Saving Model...")
    joblib.dump(pipeline, os.path.join(models_dir, 'logistic_model.pkl'))
    print("    -> Baseline saved successfully.")

if __name__ == "__main__":
    train_baseline()