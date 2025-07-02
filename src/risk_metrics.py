#!/usr/bin/env python3
# Financial Cost-Matrix Pipeline
# Replaces standard accuracy with financial risk evaluation


import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Optional
from sklearn.metrics import confusion_matrix, recall_score, precision_score, f1_score


@dataclass
class CostMatrix:
    """
    Financial cost parameters for fraud detection classification outcomes.
    
    Cost Structure:
        FN (Missed Fraud)  : -$100 capital loss (chargebacks, penalties)
        FP (Flagged Legit) : -$10  operational friction (customer impact)
        TP (Caught Fraud)  : $0    successful prevention
        TN (Passed Legit)  : $0    normal operations
    """
    fn_cost: float = -100.0
    fp_cost: float = -10.0
    tp_cost: float = 0.0
    tn_cost: float = 0.0
    
    def __post_init__(self):
        if self.fn_cost > 0 or self.fp_cost > 0:
            raise ValueError("FN and FP costs must be <= 0 (losses).")
    
    @property
    def asymmetry_ratio(self) -> float:
        if self.fp_cost == 0:
            return float("inf")
        return abs(self.fn_cost / self.fp_cost)
    
    def describe(self) -> str:
        return (
            f"Cost Matrix Configuration:\n"
            f"  False Negative (Missed Fraud)  : ${self.fn_cost:>10.2f}\n"
            f"  False Positive (Flagged Legit) : ${self.fp_cost:>10.2f}\n"
            f"  Asymmetry Ratio (FN/FP)        : {self.asymmetry_ratio:.1f}x\n"
        )


def calculate_financial_loss(y_true, y_pred, cost_matrix):
    """Calculate total dollar loss using the cost-matrix framework."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fn_loss = fn * cost_matrix.fn_cost
    fp_loss = fp * cost_matrix.fp_cost
    total = fn_loss + fp_loss + tp * cost_matrix.tp_cost + tn * cost_matrix.tn_cost
    return {
        "total_loss": total, "fn_loss": fn_loss, "fp_loss": fp_loss,
        "n_fn": int(fn), "n_fp": int(fp), "n_tp": int(tp), "n_tn": int(tn),
    }


def find_optimal_threshold(y_true, y_proba, cost_matrix, threshold_range=None):
    """
    Sweep thresholds 0.01-0.99 to find the decision boundary
    minimizing total financial loss.
    """
    if threshold_range is None:
        threshold_range = np.arange(0.01, 1.00, 0.01)
    
    losses, metrics_list = [], []
    for t in threshold_range:
        y_pred = (y_proba >= t).astype(int)
        result = calculate_financial_loss(y_true, y_pred, cost_matrix)
        losses.append(result["total_loss"])
        metrics_list.append({
            "threshold": round(t, 2),
            "total_loss": result["total_loss"],
            "fn_count": result["n_fn"], "fp_count": result["n_fp"],
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "precision": precision_score(y_true, y_pred, zero_division=0),
        })
    
    losses = np.array(losses)
    optimal_idx = np.argmin(np.abs(losses))
    
    return {
        "optimal_threshold": round(threshold_range[optimal_idx], 2),
        "min_loss": losses[optimal_idx],
        "thresholds": threshold_range,
        "losses": losses,
        "threshold_metrics": metrics_list,
    }


def generate_risk_report(y_true, y_proba, cost_matrix, model_name="XGBoost Fraud Detector"):
    """Generate institutional risk report comparing standard vs optimized threshold."""
    # Standard threshold
    y_std = (y_proba >= 0.50).astype(int)
    std = calculate_financial_loss(y_true, y_std, cost_matrix)
    std_r = recall_score(y_true, y_std)
    std_p = precision_score(y_true, y_std, zero_division=0)
    std_f = f1_score(y_true, y_std)
    
    # Optimal threshold
    opt_result = find_optimal_threshold(y_true, y_proba, cost_matrix)
    opt_t = opt_result["optimal_threshold"]
    y_opt = (y_proba >= opt_t).astype(int)
    opt = calculate_financial_loss(y_true, y_opt, cost_matrix)
    opt_r = recall_score(y_true, y_opt)
    opt_p = precision_score(y_true, y_opt, zero_division=0)
    opt_f = f1_score(y_true, y_opt)
    
    savings = opt["total_loss"] - std["total_loss"]
    pct = (1 - abs(opt["total_loss"]) / abs(std["total_loss"])) * 100 if std["total_loss"] != 0 else 0
    
    lines = [
        "FINANCIAL RISK ASSESSMENT REPORT",
        f"Model: {model_name}",
        f"\n{cost_matrix.describe()}",
        "\nCOMPARATIVE THRESHOLD ANALYSIS",
        f"\n  {'Metric':<35s} {'Standard':>12s} {'Optimized':>12s}",
        f"  {'Decision Threshold':<35s} {'0.50':>12s} {opt_t:>12.2f}",
        f"  {'Recall (Fraud Detection Rate)':<35s} {std_r:>12.4f} {opt_r:>12.4f}",
        f"  {'Precision':<35s} {std_p:>12.4f} {opt_p:>12.4f}",
        f"  {'F1-Score':<35s} {std_f:>12.4f} {opt_f:>12.4f}",
        f"\n  {'False Negatives (Missed Fraud)':<35s} {std['n_fn']:>12,} {opt['n_fn']:>12,}",
        f"  {'False Positives (Flagged Legit)':<35s} {std['n_fp']:>12,} {opt['n_fp']:>12,}",
        "\nFINANCIAL IMPACT ANALYSIS",
        f"\n  {'Loss from Missed Fraud (FN)':<35s} ${std['fn_loss']:>12,.2f} ${opt['fn_loss']:>12,.2f}",
        f"  {'Loss from False Alarms (FP)':<35s} ${std['fp_loss']:>12,.2f} ${opt['fp_loss']:>12,.2f}",
        f"  {'TOTAL FINANCIAL LOSS':<35s} ${std['total_loss']:>12,.2f} ${opt['total_loss']:>12,.2f}",
        "\nBUSINESS IMPACT SUMMARY",
        f"\n  Dollar Savings (Optimized vs Standard) : ${savings:>+,.2f}",
        f"  Loss Reduction                         : {pct:>+.1f}%",
        f"  Additional Fraud Caught                : {std['n_fn'] - opt['n_fn']:>+,}",
        f"  Additional False Alarms                : {opt['n_fp'] - std['n_fp']:>+,}",
        "\n",
    ]
    ]
    return "\n".join(lines)
