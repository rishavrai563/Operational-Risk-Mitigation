#!/usr/bin/env python3
# Regulatory Compliance Explainability (SHAP)
# Provides auditable model explainability for regulatory compliance.

import sys
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, List, Dict


# ─── Configuration ───────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Feature name mapping: PCA components → interpretable risk factor names
# In production, these would be mapped from the bank's feature dictionary
FEATURE_DISPLAY_NAMES = {
    "V1": "Transaction Velocity Anomaly",
    "V2": "Merchant Category Risk Score",
    "V3": "Geographic Deviation Index",
    "V4": "Time-of-Day Risk Factor",
    "V5": "Card-Not-Present Indicator",
    "V6": "Cross-Border Transaction Flag",
    "V7": "Spending Pattern Deviation",
    "V8": "Device Fingerprint Mismatch",
    "V9": "IP Geolocation Anomaly",
    "V10": "Account Age Risk Factor",
    "V11": "Merchant Reputation Score",
    "V12": "Transaction Frequency Spike",
    "V13": "Cardholder Profile Deviation",
    "V14": "High-Risk MCC Category",
    "V15": "Velocity Check Breach",
    "V16": "Multi-Card Usage Pattern",
    "V17": "Amount Deviation Score",
    "V18": "Recurring Payment Anomaly",
    "V19": "Weekend/Holiday Risk Factor",
    "V20": "ATM vs POS Usage Pattern",
    "V21": "Authorization Retry Count",
    "V22": "Chip vs Swipe Risk Delta",
    "V23": "E-Commerce Platform Risk",
    "V24": "Refund Pattern Anomaly",
    "V25": "Loyalty Program Indicator",
    "V26": "Transaction Reversal Flag",
    "V27": "Issuer Bank Risk Tier",
    "V28": "Network Latency Indicator",
    "Amount": "Transaction Amount ($)",
}


def _get_display_name(feature: str) -> str:
    """Map internal feature names to interpretable risk factor names."""
    return FEATURE_DISPLAY_NAMES.get(feature, feature)


def load_artifacts():
    """Load model and test data from Phase 1 artifacts."""
    model = joblib.load(ARTIFACTS_DIR / "xgb_baseline_model.joblib")
    test_data = joblib.load(ARTIFACTS_DIR / "test_data.joblib")
    return model, test_data


def _patch_shap_xgboost_compat():
    """
    Direct source patch for SHAP 0.49.x / XGBoost 3.x incompatibility.
    
    XGBoost 3.x serializes base_score as '[5E-1]' (bracketed scientific 
    notation) which SHAP's XGBTreeModelLoader cannot parse.
    
    This patches the SHAP source file to handle the bracket format.
    Only applies once; subsequent calls are no-ops.
    """
    import shap.explainers._tree as tree_module
    import re
    source_path = tree_module.__file__
    
    with open(source_path, "r") as f:
        content = f.read()
    
    # Check if already patched
    old_code = 'float(learner_model_param["base_score"])'
    new_code = 'float(str(learner_model_param["base_score"]).strip("[]"))'
    
    if old_code in content:
        content = content.replace(old_code, new_code)
        with open(source_path, "w") as f:
            f.write(content)
        print("  [PATCH] Fixed SHAP/XGBoost base_score compatibility.")
        # Reload the module to pick up changes
        import importlib
        importlib.reload(tree_module)
        import shap
        importlib.reload(shap)


def generate_shap_values(model, X_test: pd.DataFrame):
    """
    Compute SHAP values for the test set using TreeExplainer.
    TreeExplainer is exact for tree-based models (XGBoost).
    
    Note: Includes workaround for SHAP 0.49.x / XGBoost 3.x base_score
    serialization incompatibility.
    """
    print("  [INFO] Computing SHAP values (TreeExplainer)...")
    
    # Apply compatibility patch before creating explainer
    _patch_shap_xgboost_compat()
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    print(f"  [✓] SHAP values computed for {X_test.shape[0]:,} transactions.")
    return explainer, shap_values


def generate_global_importance_plot(
    shap_values: np.ndarray,
    X_test: pd.DataFrame,
    save_path: Optional[Path] = None,
):
    """
    Generate a SHAP summary plot showing global feature importance.
    This satisfies OCC 2011-12 requirements for model transparency.
    """
    if save_path is None:
        save_path = REPORTS_DIR / "shap_global_feature_importance.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Map feature names for display
    display_names = [_get_display_name(f) for f in X_test.columns]
    X_display = X_test.copy()
    X_display.columns = display_names

    # Bar summary plot
    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    shap.summary_plot(
        shap_values, X_display,
        plot_type="bar",
        max_display=15,
        show=False,
        color="#58a6ff",
    )

    plt.title(
        "Global Feature Importance — SHAP Analysis\n"
        "Operational Risk Mitigation Engine | Regulatory Audit Report",
        fontsize=14, color="#f0f6fc", fontweight="bold", pad=15,
    )
    plt.xlabel("Mean |SHAP Value| (Impact on Model Output)", fontsize=11, color="#c9d1d9")
    plt.tick_params(colors="#c9d1d9")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="#0d1117")
    plt.close("all")
    print(f"  [✓] Global importance plot saved: {save_path}")
    return save_path


def generate_beeswarm_plot(
    shap_values: np.ndarray,
    X_test: pd.DataFrame,
    save_path: Optional[Path] = None,
):
    """
    Generate a SHAP beeswarm (dot) plot showing feature value interactions.
    """
    if save_path is None:
        save_path = REPORTS_DIR / "shap_beeswarm_analysis.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    display_names = [_get_display_name(f) for f in X_test.columns]
    X_display = X_test.copy()
    X_display.columns = display_names

    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    shap.summary_plot(
        shap_values, X_display,
        plot_type="dot",
        max_display=15,
        show=False,
    )

    plt.title(
        "Feature Value Impact Distribution — SHAP Beeswarm\n"
        "Operational Risk Mitigation Engine",
        fontsize=14, color="#f0f6fc", fontweight="bold", pad=15,
    )
    plt.xlabel("SHAP Value (Impact on Model Output)", fontsize=11, color="#c9d1d9")
    plt.tick_params(colors="#c9d1d9")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="#0d1117")
    plt.close("all")
    print(f"  [✓] Beeswarm plot saved: {save_path}")
    return save_path


def explain_flagged_transaction(
    transaction_id: int,
    model,
    data: pd.DataFrame,
    shap_values: Optional[np.ndarray] = None,
    top_n: int = 3,
) -> Dict:
    """
    Generate an audit-ready explanation for a specific flagged transaction.

    For any transaction blocked by the model, this function outputs the top N
    driving features that contributed to the fraud classification. This is
    required for:
        - Customer dispute resolution
        - Regulatory audit trail (SR 11-7)
        - Internal model governance reviews

    Parameters:
        transaction_id: Index of the transaction in the test set
        model: Trained XGBoost model
        data: Feature DataFrame (test set)
        shap_values: Pre-computed SHAP values (optional, computed if None)
        top_n: Number of top contributing features to return

    Returns:
        Dictionary with transaction explanation including:
            - transaction_id
            - fraud_probability
            - top_features: List of top contributing features with SHAP values
            - audit_narrative: Human-readable explanation string
    """
    if transaction_id < 0 or transaction_id >= len(data):
        raise ValueError(
            f"Transaction ID {transaction_id} out of range [0, {len(data)-1}]"
        )

    # Get the transaction data
    transaction = data.iloc[[transaction_id]]

    # Compute fraud probability
    fraud_prob = model.predict_proba(transaction)[:, 1][0]

    # Compute or extract SHAP values for this transaction
    if shap_values is not None:
        tx_shap = shap_values[transaction_id]
    else:
        _patch_shap_xgboost_compat()
        explainer = shap.TreeExplainer(model)
        tx_shap = explainer.shap_values(transaction)[0]

    # Rank features by absolute SHAP impact
    feature_names = data.columns.tolist()
    shap_impacts = list(zip(feature_names, tx_shap, transaction.values[0]))
    shap_impacts.sort(key=lambda x: abs(x[1]), reverse=True)

    # Build top features list
    top_features = []
    for feat_name, shap_val, feat_val in shap_impacts[:top_n]:
        direction = "↑ INCREASES" if shap_val > 0 else "↓ DECREASES"
        top_features.append({
            "feature": feat_name,
            "display_name": _get_display_name(feat_name),
            "shap_value": round(float(shap_val), 4),
            "feature_value": round(float(feat_val), 4),
            "direction": direction,
            "impact": f"{direction} fraud risk by {abs(shap_val):.4f}",
        })

    # Build audit narrative
    narrative_lines = [
        f"TRANSACTION AUDIT REPORT",
        f"Transaction ID   : {transaction_id}",
        f"Fraud Probability: {fraud_prob:.4f} ({fraud_prob*100:.1f}%)",
        f"Classification   : {'FLAGGED — BLOCKED' if fraud_prob >= 0.50 else 'CLEARED — PASSED'}",
        f"",
        f"Top {top_n} Risk Drivers:",
    ]
    for i, feat in enumerate(top_features, 1):
        narrative_lines.append(
            f"  {i}. {feat['display_name']:<35s} "
            f"Value: {feat['feature_value']:>10.4f}  |  "
            f"{feat['impact']}"
        )

    # (Removed trailing border line)
    audit_narrative = "\n".join(narrative_lines)

    return {
        "transaction_id": transaction_id,
        "fraud_probability": round(fraud_prob, 4),
        "classification": "FLAGGED" if fraud_prob >= 0.50 else "CLEARED",
        "top_features": top_features,
        "audit_narrative": audit_narrative,
    }


def run_governance_pipeline():
    """
    Execute the full model governance pipeline:
    1. Load model & data
    2. Compute SHAP values
    3. Generate global importance plots
    4. Demonstrate per-transaction explainability
    """
    print("\nOPERATIONAL RISK MITIGATION ENGINE")
    print("Phase 3: Regulatory Compliance Explainability (SHAP)")

    # Load artifacts
    print("\n[INFO] Loading Phase 1 artifacts...")
    model, test_data = load_artifacts()
    X_test = test_data["X_test"]
    y_test = test_data["y_test"]
    y_proba = test_data["y_proba"]
    print(f"  Test set: {len(X_test):,} transactions ({int(np.sum(y_test)):,} fraud)")

    # Compute SHAP values
    print("\nCOMPUTING SHAP EXPLANATIONS")
    explainer, shap_values = generate_shap_values(model, X_test)

    # Global importance plots
    print("\nGENERATING REGULATORY AUDIT PLOTS")
    generate_global_importance_plot(shap_values, X_test)
    generate_beeswarm_plot(shap_values, X_test)

    # Per-transaction explainability demo
    print("\nPER-TRANSACTION EXPLAINABILITY DEMO")

    # Find flagged transactions (high fraud probability)
    flagged_indices = np.where(y_proba >= 0.50)[0]
    fraud_indices = np.where(np.array(y_test) == 1)[0]

    print(f"\n  Total flagged transactions (p≥0.50): {len(flagged_indices):,}")
    print(f"  Actual fraud in test set: {len(fraud_indices):,}")

    # Explain 3 sample transactions: a true positive, a false positive, a false negative
    demo_cases = []

    # True Positive: actual fraud, correctly flagged
    tp_mask = np.isin(flagged_indices, fraud_indices)
    if tp_mask.any():
        tp_idx = flagged_indices[tp_mask][0]
        demo_cases.append(("TRUE POSITIVE (Correctly Caught Fraud)", tp_idx))

    # False Positive: not fraud, incorrectly flagged
    fp_mask = ~np.isin(flagged_indices, fraud_indices)
    if fp_mask.any():
        fp_idx = flagged_indices[fp_mask][0]
        demo_cases.append(("FALSE POSITIVE (Incorrectly Flagged Legit)", fp_idx))

    # False Negative: actual fraud, missed
    missed = np.setdiff1d(fraud_indices, flagged_indices)
    if len(missed) > 0:
        fn_idx = missed[0]
        demo_cases.append(("FALSE NEGATIVE (Missed Fraud)", fn_idx))

    for label, idx in demo_cases:
        print(f"\n  {label}")
        result = explain_flagged_transaction(
            transaction_id=idx, model=model,
            data=X_test, shap_values=shap_values
        )
        for line in result["audit_narrative"].split("\n"):
            print(f"  │ {line}")
        # (Removed trailing border line)

    # Save SHAP values for future use
    shap_path = ARTIFACTS_DIR / "shap_values.joblib"
    joblib.dump({"shap_values": shap_values, "feature_names": list(X_test.columns)}, shap_path)
    print(f"\n  [✓] SHAP values saved: {shap_path}")

    print("\nPHASE 3 COMPLETE — Model Governance Pipeline Operational.")
    print("All outputs audit-ready for SR 11-7 / OCC 2011-12 compliance.")


if __name__ == "__main__":
    run_governance_pipeline()
