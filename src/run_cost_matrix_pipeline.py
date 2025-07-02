#!/usr/bin/env python3
# Cost-Matrix Pipeline Orchestrator
# Loads artifacts, runs optimization, generates reports.


import sys
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# Ensure src/ is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.risk_metrics import CostMatrix, find_optimal_threshold, generate_risk_report


def plot_threshold_sweep(optimization_result, reports_dir):
    """Generate the Threshold vs Financial Loss plot."""
    thresholds = optimization_result["thresholds"]
    losses = optimization_result["losses"]
    opt_t = optimization_result["optimal_threshold"]
    opt_loss = optimization_result["min_loss"]

    fig, ax1 = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor("#0d1117")
    ax1.set_facecolor("#0d1117")

    # Loss curve
    ax1.plot(thresholds, losses, color="#58a6ff", linewidth=2.2, label="Total Financial Loss", zorder=3)
    ax1.axvline(x=0.50, color="#f85149", linestyle="--", linewidth=1.5, alpha=0.8, label="Standard Threshold (0.50)")
    ax1.axvline(x=opt_t, color="#3fb950", linestyle="--", linewidth=2, alpha=0.9, label=f"Optimal Threshold ({opt_t:.2f})")
    ax1.scatter([opt_t], [opt_loss], color="#3fb950", s=120, zorder=5, edgecolors="white", linewidth=1.5)
    ax1.annotate(
        f"  Optimal: t={opt_t:.2f}\n  Loss: ${opt_loss:,.0f}",
        xy=(opt_t, opt_loss), fontsize=10, color="#3fb950",
        xytext=(opt_t + 0.08, opt_loss * 0.85),
        arrowprops=dict(arrowstyle="->", color="#3fb950", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#161b22", edgecolor="#3fb950", alpha=0.9),
    )

    # Standard threshold annotation
    std_idx = np.argmin(np.abs(thresholds - 0.50))
    std_loss = losses[std_idx]
    ax1.scatter([0.50], [std_loss], color="#f85149", s=100, zorder=5, edgecolors="white", linewidth=1.5)
    ax1.annotate(
        f"  Standard: t=0.50\n  Loss: ${std_loss:,.0f}",
        xy=(0.50, std_loss), fontsize=10, color="#f85149",
        xytext=(0.55, std_loss * 1.15),
        arrowprops=dict(arrowstyle="->", color="#f85149", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#161b22", edgecolor="#f85149", alpha=0.9),
    )

    # Recall overlay (secondary axis)
    ax2 = ax1.twinx()
    recalls = [m["recall"] for m in optimization_result["threshold_metrics"]]
    ax2.plot(thresholds, recalls, color="#d2a8ff", linewidth=1.5, alpha=0.6, linestyle=":", label="Recall")
    ax2.set_ylabel("Recall (Fraud Detection Rate)", color="#d2a8ff", fontsize=12)
    ax2.tick_params(axis="y", colors="#d2a8ff")
    ax2.spines["right"].set_color("#d2a8ff")

    # Styling
    ax1.set_xlabel("Classification Threshold", fontsize=13, color="#c9d1d9")
    ax1.set_ylabel("Total Financial Loss ($)", fontsize=13, color="#58a6ff")
    ax1.set_title(
        "Cost-Benefit Optimization: Threshold vs Financial Loss\nOperational Risk Mitigation Engine",
        fontsize=15, color="#f0f6fc", fontweight="bold", pad=20,
    )
    ax1.tick_params(colors="#8b949e")
    ax1.spines["bottom"].set_color("#30363d")
    ax1.spines["left"].set_color("#58a6ff")
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax1.grid(True, alpha=0.15, color="#8b949e")
    ax1.legend(loc="upper left", fontsize=10, facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax2.legend(loc="upper right", fontsize=10, facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9")

    plt.tight_layout()
    plot_path = reports_dir / "threshold_vs_financial_loss.png"
    plt.savefig(plot_path, dpi=200, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"\n  [✓] Plot saved: {plot_path}")
    return plot_path


def main():
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
    REPORTS_DIR = PROJECT_ROOT / "reports"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nOPERATIONAL RISK MITIGATION ENGINE")
    print("Phase 2: Financial Cost-Matrix Pipeline")

    # Load Phase 1 artifacts
    print("\n[INFO] Loading Phase 1 artifacts...")
    try:
        model = joblib.load(ARTIFACTS_DIR / "xgb_baseline_model.joblib")
        test_data = joblib.load(ARTIFACTS_DIR / "test_data.joblib")
        baseline = joblib.load(ARTIFACTS_DIR / "baseline_metrics.joblib")
    except FileNotFoundError as e:
        print(f"[ERROR] Phase 1 artifacts not found: {e}")
        print("[INFO]  Run 'python scripts/baseline_evaluation.py' first.")
        sys.exit(1)

    X_test = test_data["X_test"]
    y_test = test_data["y_test"]
    y_proba = test_data["y_proba"]

    print(f"  Test set size  : {len(y_test):,}")
    print(f"  Fraud cases    : {int(np.sum(y_test)):,}")
    print(f"  Baseline Recall: {baseline['recall']:.4f}")

    # Configure institutional cost matrix
    cost_matrix = CostMatrix(fn_cost=-100.0, fp_cost=-10.0)
    print(f"\n{cost_matrix.describe()}")

    # Run threshold optimization
    print("\nRUNNING THRESHOLD SWEEP (0.01 → 0.99)")
    optimization = find_optimal_threshold(y_test, y_proba, cost_matrix)
    print(f"\n  Optimal Threshold : {optimization['optimal_threshold']:.2f}")
    print(f"  Minimum Loss      : ${optimization['min_loss']:,.2f}")

    # Generate full risk report
    report = generate_risk_report(y_test, y_proba, cost_matrix)
    print(f"\n{report}")

    # Save report to file
    report_path = REPORTS_DIR / "risk_assessment_report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\n  [✓] Report saved: {report_path}")

    # Generate visualization
    plot_threshold_sweep(optimization, REPORTS_DIR)

    # Save optimization results
    opt_path = ARTIFACTS_DIR / "optimization_results.joblib"
    joblib.dump(optimization, opt_path)
    print(f"  [✓] Optimization data saved: {opt_path}")

    print("\nPHASE 2 COMPLETE — Cost-Matrix Pipeline Operational.")


if __name__ == "__main__":
    main()
