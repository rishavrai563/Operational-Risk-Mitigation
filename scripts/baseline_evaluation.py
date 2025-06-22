#!/usr/bin/env python3
# Baseline Model Evaluation
# Reproduces original notebook pipeline and extracts baseline metrics.

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATASET_FILENAME = "creditcard.csv"
RANDOM_STATE = 100
TEST_SIZE = 0.2

# XGBoost hyperparameters (from original EDA+ML.ipynb GridSearchCV best result)
XGB_PARAMS = {
    "max_depth": 2,
    "n_estimators": 200,
    "learning_rate": 0.2,
    "subsample": 0.9,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "use_label_encoder": False,
    "random_state": 42,
}


def load_dataset() -> pd.DataFrame:
    """
    Load the creditcard.csv dataset. Attempts local path first,
    then falls back to kagglehub download.
    """
    local_path = DATA_DIR / DATASET_FILENAME
    
    if local_path.exists():
        print(f"[INFO] Loading dataset from local path: {local_path}")
        return pd.read_csv(local_path)
    
    # Try alternative locations
    alt_paths = [
        PROJECT_ROOT / DATASET_FILENAME,
        Path.home() / ".kaggle" / "datasets" / "mlg-ulb" / "creditcardfraud" / DATASET_FILENAME,
    ]
    
    for p in alt_paths:
        if p.exists():
            print(f"[INFO] Loading dataset from: {p}")
            return pd.read_csv(p)
    
    # Fallback: download via kagglehub
    print("[INFO] Dataset not found locally. Downloading via kagglehub...")
    try:
        import kagglehub
        dataset_path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
        csv_path = Path(dataset_path) / DATASET_FILENAME
        if csv_path.exists():
            # Copy to local data dir for future runs
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(csv_path, local_path)
            print(f"[INFO] Dataset cached to: {local_path}")
            return pd.read_csv(csv_path)
    except Exception as e:
        print(f"[ERROR] kagglehub download failed: {e}")
    
    print("MANUAL SETUP REQUIRED")
    print(f"Download creditcard.csv from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
    print(f"Place it in: {DATA_DIR}/")
    sys.exit(1)


def preprocess(df: pd.DataFrame):
    """
    Replicate the original notebook's preprocessing:
    1. StandardScaler on Amount
    2. Drop Time column
    3. Train/Test split
    4. SMOTE on training set only
    """
    print("\nPREPROCESSING PIPELINE")
    
    # Scale Amount
    scaler = StandardScaler()
    df["Amount"] = scaler.fit_transform(df[["Amount"]])
    
    # Drop Time (non-predictive in this context)
    df = df.drop("Time", axis=1)
    
    # Separate features and target
    X = df.drop("Class", axis=1)
    y = df["Class"]
    
    print(f"  Total transactions    : {len(df):,}")
    print(f"  Fraudulent (Class=1)  : {y.sum():,} ({100*y.mean():.3f}%)")
    print(f"  Legitimate (Class=0)  : {(y==0).sum():,}")
    print(f"  Features              : {X.shape[1]}")
    
    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    print(f"\n  Train set size        : {len(X_train):,}")
    print(f"  Test set size         : {len(X_test):,}")
    
    # SMOTE oversampling (training set only — no data leakage)
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"  Post-SMOTE train size : {len(X_train_resampled):,}")
    print(f"  Post-SMOTE class dist : {dict(pd.Series(y_train_resampled).value_counts())}")
    
    return X_train_resampled, X_test, y_train_resampled, y_test, scaler


def train_model(X_train, y_train):
    """
    Train XGBoost with the original notebook's best hyperparameters.
    """
    print("\nMODEL TRAINING: XGBoost Classifier")
    
    for k, v in XGB_PARAMS.items():
        print(f"  {k:25s}: {v}")
    
    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X_train, y_train)
    
    print("\n  [✓] Model training complete.")
    return model


def evaluate_baseline(model, X_test, y_test):
    """
    Generate baseline metrics at the default 0.50 threshold.
    """
    print("\nBASELINE EVALUATION (Threshold = 0.50)")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Core metrics
    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_roc = roc_auc_score(y_test, y_proba)
    
    # Confusion Matrix
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    print(f"\n  {'Metric':<25s} {'Score':>10s}")
    print(f"  {'Recall (Sensitivity)':<25s} {recall:>10.4f}")
    print(f"  {'Precision':<25s} {precision:>10.4f}")
    print(f"  {'F1-Score':<25s} {f1:>10.4f}")
    print(f"  {'AUC-ROC':<25s} {auc_roc:>10.4f}")
    
    print(f"\n  Confusion Matrix:")
    print(f"  {'':>20s} Predicted=0  Predicted=1")
    print(f"  {'Actual=0 (Legit)':<20s} {tn:>10,}  {fp:>10,}")
    print(f"  {'Actual=1 (Fraud)':<20s} {fn:>10,}  {tp:>10,}")
    
    print(f"\n  Full Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))
    
    return {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "auc_roc": auc_roc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def save_artifacts(model, X_test, y_test, y_proba, scaler, metrics):
    """
    Persist model, test data, and baseline metrics for Phase 2 consumption.
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = ARTIFACTS_DIR / "xgb_baseline_model.joblib"
    joblib.dump(model, model_path)
    
    # Save scaler
    scaler_path = ARTIFACTS_DIR / "amount_scaler.joblib"
    joblib.dump(scaler, scaler_path)
    
    # Save test data + probabilities
    test_data = {
        "X_test": X_test,
        "y_test": y_test,
        "y_proba": y_proba,
        "feature_names": list(X_test.columns),
    }
    test_path = ARTIFACTS_DIR / "test_data.joblib"
    joblib.dump(test_data, test_path)
    
    # Save baseline metrics
    metrics_path = ARTIFACTS_DIR / "baseline_metrics.joblib"
    joblib.dump(metrics, metrics_path)
    
    print("\nARTIFACTS SAVED")
    print(f"  Model    : {model_path}")
    print(f"  Scaler   : {scaler_path}")
    print(f"  Test data: {test_path}")
    print(f"  Metrics  : {metrics_path}")


def main():
    print("OPERATIONAL RISK MITIGATION ENGINE")
    print("Phase 1: Baseline Model Evaluation")
    
    # 1. Load data
    df = load_dataset()
    
    # 2. Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess(df)
    
    # 3. Train
    model = train_model(X_train, y_train)
    
    # 4. Evaluate
    metrics = evaluate_baseline(model, X_test, y_test)
    
    # 5. Save artifacts
    y_proba = model.predict_proba(X_test)[:, 1]
    save_artifacts(model, X_test, y_test, y_proba, scaler, metrics)
    
    print("\nPHASE 1 COMPLETE — Baseline locked.")
    print("Proceed to Phase 2: Financial Cost-Matrix Pipeline")


if __name__ == "__main__":
    main()
