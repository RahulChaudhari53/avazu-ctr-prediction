import pandas as pd
import os
import joblib
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, log_loss, classification_report, f1_score

# ------------------- Setup Paths -------------------
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
processed_dir = os.path.join(base_dir, 'data', 'processed')
models_dir = os.path.join(base_dir, 'models')

# ------------------- Training Function -------------------
def train_xgboost():
    print("================================================================")
    print("   PHASE 7b: CHAMPION MODEL TRAINING (XGBOOST)")
    print("================================================================")
    
    # ------------------- Load Data -------------------
    print("Loading training data...")
    X_train = joblib.load(os.path.join(processed_dir, 'X_train.pkl'))
    y_train = joblib.load(os.path.join(processed_dir, 'y_train.pkl'))
    X_test = joblib.load(os.path.join(processed_dir, 'X_test.pkl'))
    y_test = joblib.load(os.path.join(processed_dir, 'y_test.pkl'))

    # ------------------- 1. Configure Model -------------------
    print("\n[1] Configuring XGBoost (Gradient Boosted Trees)...")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=5,
        eval_metric='logloss',
        use_label_encoder=False,  # Optional; ignored in recent versions
        random_state=42,
        n_jobs=-1
    )

    # ------------------- 2. Train Model -------------------
    print("[2] Training Model (Capturing Non-Linear Relationships)...")
    model.fit(X_train, y_train)

    # ------------------- 3. Evaluate -------------------
    print("\n[3] EVALUATION (Test Set)")
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_pred_prob)
    loss = log_loss(y_test, y_pred_prob)
    print(f"    AUC Score: {auc:.4f}")
    print(f"    Log Loss:  {loss:.4f}")

    baseline_auc = 0.6435
    lift = ((auc - baseline_auc) / baseline_auc) * 100
    print(f"\n    -> PERFORMANCE LIFT: +{lift:.2f}% over Baseline.")

    # ------------------- 4. Find Optimal Threshold -------------------
    thresholds = np.arange(0.1, 0.9, 0.01)
    f1_scores = []

    for t in thresholds:
        y_pred_thresh = (y_pred_prob >= t).astype(int)
        f1_scores.append(f1_score(y_test, y_pred_thresh))

    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    print(f"\n    Optimal Threshold for 'Click' class: {best_threshold:.2f} (Max F1: {f1_scores[best_idx]:.4f})")

    # Predict using optimal threshold
    y_pred_final = (y_pred_prob >= best_threshold).astype(int)
    print("\n    Classification Report (Threshold Adjusted):")
    print(classification_report(y_test, y_pred_final, target_names=['No Click', 'Click']))

    # ------------------- 5. Save Model -------------------
    print("[4] Saving Champion Model...")
    joblib.dump({
        'model': model,
        'threshold': best_threshold
    }, os.path.join(models_dir, 'xgboost_model.pkl'))
    print("    -> Model + threshold saved successfully.")

# ------------------- Run Script -------------------
if __name__ == "__main__":
    train_xgboost()
