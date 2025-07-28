<div align="center">

# 🛡️ Operational Risk Mitigation Engine
### Credit Card Fraud Detection — Institutional-Grade Pipeline

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boosting-FF6600?style=for-the-badge)](https://xgboost.ai)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-8B5CF6?style=for-the-badge)](https://shap.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

*A cost-sensitive fraud detection pipeline engineered for operational risk mitigation in payment card networks. Replaces standard academic accuracy metrics with a **Financial Cost-Matrix Framework** and **SHAP-based regulatory compliance explainability** (SR 11-7 / OCC 2011-12).*

---

</div>

## 📋 Table of Contents

- [Business Impact](#-business-impact)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [Pipeline Phases](#-pipeline-phases)
- [Deployment](#-deployment)
- [Regulatory Compliance](#-regulatory-compliance)
- [License](#-license)

---

## 💰 Business Impact

The standard academic approach uses a **0.50 classification threshold** optimizing for accuracy — a metric that is **meaningless** when classes are imbalanced at 99.83% / 0.17%. Our Cost-Matrix Pipeline replaces this with a financially-optimized decision boundary.

| Metric | Standard (t=0.50) | Optimized (t=0.89) | Delta |
|--------|-------------------|---------------------|-------|
| **Total Financial Loss** | **-$5,990** | **-$2,510** | **+$3,480 saved** |
| Loss Reduction | — | — | **58.1%** |
| Recall (Fraud Detection Rate) | 0.8333 | 0.8125 | -0.0208 |
| Precision | 0.1541 | 0.5235 | +0.3694 |
| F1-Score | 0.2602 | 0.6367 | +0.3765 |
| False Alarms Eliminated | — | — | **368 transactions** |

> **Key Insight:** The 10:1 FN/FP cost asymmetry ($100 missed fraud vs $10 false alarm) reveals that **false positive costs dominated** the loss at the standard threshold. Raising the threshold to 0.89 slashes operational friction by 84% while maintaining 81.25% fraud detection rate.

### Cost-Matrix Configuration

| Classification Outcome | Financial Impact | Description |
|------------------------|-----------------|-------------|
| **False Negative** (Missed Fraud) | **-$100** | Capital loss: chargebacks, regulatory penalties, reputational damage |
| **False Positive** (Flagged Legit) | **-$10** | Operational friction: customer service, declined transactions, churn risk |
| True Positive (Caught Fraud) | $0 | Successful fraud prevention — no loss incurred |
| True Negative (Passed Legit) | $0 | Normal transaction processing — no loss incurred |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA INGESTION LAYER                         │
│  Kaggle ULB Dataset → 284,807 transactions → PCA features      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                  PREPROCESSING PIPELINE                         │
│  StandardScaler(Amount) → SMOTE Oversampling → Feature Matrix   │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                   MODEL TRAINING ENGINE                         │
│  XGBoost Classifier (max_depth=2, n_estimators=200, lr=0.2)    │
│  GridSearchCV Hyperparameter Optimization                       │
└──────────────────────────┬──────────────────────────────────────┘
                           │
          ┌────────────────┴────────────────┐
          │                                 │
┌─────────▼──────────┐          ┌──────────▼─────────────────────┐
│  COST-MATRIX       │          │  MODEL GOVERNANCE              │
│  OPTIMIZATION      │          │  (SHAP Explainability)         │
│                    │          │                                │
│  Threshold Sweep   │          │  Global Feature Importance     │
│  0.01 → 0.99       │          │  Per-Transaction Audit Trail   │
│  Financial Loss    │          │  SR 11-7 / OCC 2011-12         │
│  Minimization      │          │  Compliance Reports            │
└─────────┬──────────┘          └──────────┬─────────────────────┘
          │                                 │
          └────────────────┬────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    RISK REPORTING LAYER                          │
│  Financial Risk Assessment Report │ Threshold Sweep Plot        │
│  SHAP Global Importance Plot      │ Transaction Audit Reports   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔧 Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Core ML Engine** | XGBoost 3.x | Gradient-boosted decision trees for binary fraud classification |
| **Explainability** | SHAP (TreeExplainer) | Exact Shapley values for tree-based model interpretation |
| **Class Balancing** | imbalanced-learn (SMOTE) | Synthetic Minority Oversampling for 0.17% fraud prevalence |
| **Data Processing** | Pandas / NumPy / scikit-learn | Feature engineering, scaling, evaluation metrics |
| **Visualization** | Matplotlib / Seaborn | Dark-themed institutional-grade plots and reports |
| **Model Persistence** | joblib | Artifact serialization for pipeline stage handoff |
| **Dataset Access** | kagglehub | Automated dataset acquisition from Kaggle |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Conda (recommended) or pip
- Kaggle account (for dataset download)

### Setup

```bash
# Clone the repository
git clone https://github.com/CodeByPinar/Credit-Card-Fraud-Detection-Project.git
cd Credit-Card-Fraud-Detection-Project

# Create and activate conda environment
conda create -n fraud_risk python=3.10 -y
conda activate fraud_risk

# Install dependencies
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn imbalanced-learn kagglehub joblib
```

### Run the Full Pipeline

```bash
# Phase 1: Baseline Model Evaluation
python scripts/baseline_evaluation.py

# Phase 2: Financial Cost-Matrix Optimization
python src/run_cost_matrix_pipeline.py

# Phase 3: SHAP Regulatory Compliance Explainability
python src/model_governance.py
```

---

## 📦 Pipeline Phases

### Phase 1 — Baseline Extraction
Reproduces the original XGBoost pipeline on the Kaggle ULB credit card dataset (284,807 transactions, 492 fraud cases). Extracts baseline Recall/Precision/F1/AUC at the standard 0.50 threshold and persists the model + test data for downstream phases.

**Baseline Results:** Recall 0.8333 | Precision 0.1541 | AUC-ROC 0.9661

### Phase 2 — Cost-Benefit Optimization
Replaces academic accuracy metrics with a **Financial Cost-Matrix** calibrated to real-world banking loss parameters. Sweeps 99 classification thresholds to find the decision boundary that minimizes total dollar loss. Generates a comparative risk assessment report.

**Result:** Optimal threshold 0.89 → **$3,480 saved (58.1% loss reduction)**

### Phase 3 — Regulatory Compliance (SHAP)
Integrates SHAP TreeExplainer for model auditability. Generates global feature importance rankings and per-transaction explanations showing the top risk drivers behind any flagged transaction. Outputs are formatted for SR 11-7 and OCC 2011-12 compliance reviews.

---

## 🏢 Deployment

### Project Structure

```
Credit-Card-Fraud-Detection-Project/
├── scripts/
│   └── baseline_evaluation.py        # Phase 1: Baseline extraction
├── src/
│   ├── __init__.py                   # Package init
│   ├── risk_metrics.py               # Phase 2: Cost-Matrix engine
│   ├── run_cost_matrix_pipeline.py   # Phase 2: Pipeline orchestrator
│   └── model_governance.py           # Phase 3: SHAP explainability
├── artifacts/                        # Serialized models & intermediate data
│   ├── xgb_baseline_model.joblib
│   ├── test_data.joblib
│   ├── baseline_metrics.joblib
│   ├── optimization_results.joblib
│   └── shap_values.joblib
├── reports/                          # Generated reports & visualizations
│   ├── risk_assessment_report.txt
│   ├── threshold_vs_financial_loss.png
│   ├── shap_global_feature_importance.png
│   └── shap_beeswarm_analysis.png
├── data/                             # Auto-downloaded dataset (gitignored)
├── EDA+ML.ipynb                      # Original academic notebook (preserved)
└── credit_card_fraud_detection_code.ipynb
```

### Production Considerations

- **Model Registry:** Serialize models with version metadata for A/B testing and rollback
- **Monitoring:** Track threshold stability and recall drift on live transaction streams
- **Cost Recalibration:** Periodically update FN/FP costs from actual chargeback data and customer LTV analysis
- **Data Pipeline:** Replace CSV ingestion with streaming connector (Kafka/Kinesis) for real-time scoring

---

## 📜 Regulatory Compliance

This pipeline is designed to satisfy the following regulatory frameworks:

| Framework | Requirement | How We Address It |
|-----------|------------|-------------------|
| **OCC 2011-12** | Model interpretability & documentation | SHAP global + local explanations with audit trails |
| **SR 11-7** | Model risk management & validation | Cost-matrix performance metrics, threshold sensitivity analysis |
| **Basel III** | Operational risk quantification | Financial loss quantification via cost-matrix framework |
| **PCI DSS** | Cardholder data protection | PCA-transformed features — no raw PII in model inputs |

---

## 📄 License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.

---

<div align="center">

*Built for operational excellence in payment fraud risk mitigation.*

**Dataset:** [Kaggle ULB Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · **284,807 transactions** · **492 fraud cases (0.173%)**

</div>