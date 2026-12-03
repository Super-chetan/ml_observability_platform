# Autonomous ML Model Observability & Drift Intelligence Platform

> **Final-Year B.E. Artificial Intelligence & Data Science Project**  
> An autonomous observability platform designed to monitor production machine-learning systems, detect data-quality defects, feature drift, prediction drift, and performance degradation, compute explainable health ratings, and provide evidence-based remediation playbooks.

---

## 1. Project Purpose & Problem Statement

### The Problem
Deploying machine learning models into production is only half the battle. In real-world environments, models operate on dynamic real-world distributions that continually diverge from the historical training baseline:
1. **Covariate Shift / Feature Drift:** Changing customer behaviors, economic fluctuations, or upstream sensor changes alter feature distributions.
2. **Data Pipeline Degradation:** Schema updates, missing values, faulty sensors, or upstream ETL errors inject corrupted or uncalibrated values into model inference.
3. **Concept Drift & Performance Decay:** The relationship between features and target outcomes evolves, eroding model accuracy and business value.
4. **Delayed Ground Truth:** In many real-world domains (e.g. loan defaults, customer churn, fraud detection), ground truth labels arrive weeks or months late, leaving teams blind to model failure.

### The Solution
This platform provides an **autonomous, full-stack ML observability control plane** that continuously evaluates models post-deployment. It offers:
- Multi-statistical feature drift detection (PSI, Kolmogorov-Smirnov, Wasserstein distance, Chi-Square).
- Automated data quality and schema compliance verification.
- Output prediction drift and predictive uncertainty entropy monitoring.
- Explainable AI (SHAP) integrated with drift severity to compute an **Observability Risk Index** ($PSI \times Importance$).
- An objective composite **Model Health Score (0-100)** with automated root-cause diagnosis.
- Actionable, evidence-based alerts and engineering playbooks.
- Robust dataset versioning, switching, and lifecycle management without deleting historical audit telemetry.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Data_Layer ["Data Management & Persistence Layer"]
        DB[(SQLite Persistence<br>observability.db)]
        REF[Reference Baseline Datasets<br>reference_v1, reference_v2]
        CURR[Production Stream Datasets<br>current_v1, current_v2, current_v3]
    end

    subgraph Core_ML ["Core ML & Registry Layer"]
        REG[Model Registry<br>Joblib / Scikit-Learn Pipelines]
        INF[Predictor & Uncertainty Engine<br>Probabilities, Confidence, Shannon Entropy]
    end

    subgraph Monitoring_Engines ["Monitoring & Observability Engines"]
        DQ[Data Quality Engine<br>Schema, Nulls, Bounds, IQR Outliers]
        DRIFT[Drift Intelligence Engine<br>PSI, KS-Test, Wasserstein, Chi2]
        PM[Prediction Drift Monitor<br>Output Probabilities & Class Shifts]
        PERF[Performance Degradation Engine<br>Supervised & Unsupervised Modes]
        CONF[Confidence Monitor<br>Margin Decay & Uncertainty Shifts]
    end

    subgraph Intelligence_Layer ["Intelligence & Decision Layer"]
        SHAP[SHAP Explainability Engine<br>Attribution & Drift-Risk Matrix]
        HEALTH[Health Score Engine<br>Multi-Factor Weighted Scoring 0-100]
        DIAG[Automated Root-Cause Diagnosis<br>Culprit Feature Isolation]
        REC[Recommendations & Alerting Engine<br>Actionable Remediation Playbooks]
    end

    subgraph Presentation_Layer ["Presentation Layer (Streamlit & Plotly)"]
        UI[Interactive Web Application<br>KPI Cards, Radial Gauges, Histograms, Scatter Quadrants]
    end

    Data_Layer --> Core_ML
    Core_ML --> Monitoring_Engines
    Monitoring_Engines --> Intelligence_Layer
    Intelligence_Layer --> Presentation_Layer
    Monitoring_Engines --> DB
    Intelligence_Layer --> DB
```

---

## 3. Technology Stack

- **Primary Backend & ML:** Python 3.12
- **Web Application Framework:** Streamlit
- **Data Visualization & Analytics:** Plotly Express & Plotly Graph Objects
- **Statistical Testing:** SciPy (`scipy.stats.ks_2samp`, `chisquare`, `wasserstein_distance`)
- **Machine Learning & Preprocessing:** Scikit-Learn (RandomForest, ColumnTransformer, Pipelines)
- **Explainable AI (XAI):** SHAP (SHapley Additive exPlanations)
- **Data Manipulation:** Pandas & NumPy
- **Persistence:** SQLite (`observability.db`)
- **Automated Testing:** Python `unittest`

---

## 4. Directory Structure

```text
ml_observability_platform/
├── app.py                         # Streamlit application entrypoint & routing
├── requirements.txt               # Dependency specifications
├── README.md                      # Architecture and operational documentation
├── observability.db               # SQLite database (auto-generated)
│
├── config/
│   └── settings.py                # System thresholds, weights, and directory paths
│
├── core/
│   ├── models.py                  # Domain models export
│   ├── database.py                # SQLite persistence manager
│   ├── registry.py                # Dataset and model registration & lifecycle
│   ├── schemas.py                 # Dataclasses & DTO schemas
│   └── orchestrator.py            # End-to-end monitoring orchestrator
│
├── data/
│   ├── demo/                      # Demonstration datasets and trained model artifacts
│   ├── reference/                 # Registered reference baseline CSVs
│   └── current/                   # Registered current/production CSVs
│
├── ml/
│   ├── model_loader.py            # Cached scikit-learn model loader
│   ├── predictor.py               # Inference, probabilities, and entropy extraction
│   └── demo_models.py             # Deterministic Customer Churn model & dataset generator
│
├── monitoring/
│   ├── data_quality.py            # Schema, null, duplicate, and outlier checks
│   ├── drift.py                   # PSI, KS, Chi2, and Wasserstein drift tests
│   ├── prediction_monitor.py      # Output probability and class drift tracking
│   ├── performance.py             # Supervised metric decay & confusion matrices
│   └── confidence.py              # Confidence and predictive uncertainty monitoring
│
├── explainability/
│   └── shap_engine.py             # SHAP values & Drift-Importance Risk Quadrant Matrix
│
├── intelligence/
│   ├── health_score.py            # Composite 0-100 model health rating
│   ├── diagnosis.py               # Root cause analysis & culprit feature isolation
│   └── recommendations.py         # Evidence-based alerts & remediation playbooks
│
├── dashboard/
│   ├── ui_components.py           # Shared CSS, metric cards, and radial gauges
│   ├── overview.py                # Executive summary dashboard & trendlines
│   ├── model_registry.py          # Model catalog & baseline metrics viewer
│   ├── dataset_management.py      # CSV upload, validation, switching & deletion
│   ├── data_quality.py            # Quality audit logs & missingness charts
│   ├── drift.py                   # PSI ranking & distribution comparator
│   ├── performance.py             # Accuracy/F1 degradation & confusion matrices
│   ├── explainability.py          # SHAP importance & Risk Quadrant Matrix
│   ├── alerts.py                  # Active incident alerts & remediation guidance
│   └── history.py                 # Immutable monitoring audit history
│
└── tests/
    ├── test_data_quality.py       # Unit tests for data quality verification
    ├── test_drift.py              # Unit tests for statistical drift calculations (KS, PSI, JS, Chi2)
    ├── test_health.py             # Unit tests for health score, normalized weights, & diagnosis
    ├── test_monitoring.py         # Unit tests for prediction drift, performance, confidence, & history
    └── test_registry.py           # Unit tests for dataset lifecycle & persistence
```

---

## 5. Key Implemented Features

### A. Model Registry & Baselines
- Supports scikit-learn pipelines serialized as `.joblib` or `.pkl`.
- Supports classification and regression task types.
- Tracks model architecture, registered features, target columns, task type, and calculated training/validation baseline metrics (Accuracy, Precision, Recall, F1, ROC-AUC, Brier score for classification; MAE, RMSE, R² for regression).
- Deterministic Customer Churn demonstration model pre-trained and saved locally.

### B. Comprehensive Dataset Management & Lifecycle
- **Version Control:** Datasets are versioned sequentially (`reference_v1`, `reference_v2`, `current_v1`, `current_v2`, `current_v3`).
- **Pre-Registration Validation:** Uploaded CSV files are audited for formatting, row count, column compatibility, missing values, and data types before activation.
- **Active Dataset Switching:** Seamlessly switch between different production cohorts through the browser interface.
- **Safe Dataset Deletion:** Users can safely remove inactive datasets after confirmation.
- **Immutable Audit Trail:** Deleting or replacing a dataset **never** deletes historical monitoring runs or telemetry.

### C. Rigorous Data Quality Engine
- Checks for missing values (warning at 1%, critical at 5%).
- Duplicate row ratio detection.
- Invalid numeric values (detecting negative values in domain non-negative columns).
- Infinite value (`np.isinf`) detection.
- Tukey's IQR ($1.5 \times IQR$) outlier detection.
- Novel / unseen categorical level detection.
- Schema mismatch (missing features, unexpected columns).

### D. Statistical Drift Intelligence
- **Population Stability Index (PSI):**
  $$\text{PSI} = \sum (\text{Actual}\% - \text{Expected}\%) \times \ln\left(\frac{\text{Actual}\%}{\text{Expected}\%}\right)$$
  - $\text{PSI} < 0.10$: No significant drift (Low severity)
  - $0.10 \le \text{PSI} < 0.20$: Moderate drift (Moderate severity)
  - $\text{PSI} \ge 0.20$: Significant drift (Significant severity)
- **Kolmogorov-Smirnov (KS) 2-Sample Test:** Two-sample test evaluating if continuous distributions differ ($p < 0.05$).
- **Jensen-Shannon Divergence:** Symmetrized information-theoretic divergence between binned continuous or categorical probabilities.
- **Chi-Square Test of Independence:** Goodness-of-fit test for discrete categorical distribution shifts.
- **Wasserstein Distance:** Quantifies Earth Mover's Distance between continuous densities.
- **Visual Distributions:** Interactive Plotly histograms, overlay densities, box plots, and granular statistics tables (mean, median, std, min, 25%, 75%, max).

### E. Model Performance & Confidence Monitoring
- **Supervised Mode:** Computes Accuracy, Precision, Recall, F1, ROC-AUC, Brier score, and Confusion Matrices for classification; MAE, RMSE, R² for regression. Displays baseline, current, absolute delta, and percentage change.
- **Unsupervised Mode:** Explicitly displays `"Performance cannot currently be evaluated because ground-truth labels are unavailable."` without fabricating fake metrics.
- **Predictive Confidence Monitoring:** For models with `predict_proba`, tracks mean confidence, median confidence, confidence distribution, percentage of low-confidence predictions (< 60%), and predictive Shannon entropy ($H = -\sum p_i \ln p_i$). Gracefully disables for models without `predict_proba`.

### F. Explainability & Drift-Risk Matrix
- Computes global SHAP feature importance using `shap.TreeExplainer`.
- Interactive SHAP summary plot distribution showing individual sample attribution spread.
- Links statistical drift directly with model attribution to calculate the **Observability Risk Index**:
  $$\text{Risk Index}(f) = \text{SHAP Importance}(f) \times \text{PSI}(f)$$
- Categorizes features into four operational quadrants:
  1. **Critical Risk:** High Drift & High Importance (Urgent ML threat)
  2. **Low Impact Drift:** High Drift & Low Importance (Benign shift)
  3. **Key Stable Driver:** Low Drift & High Importance (Reliable foundation)
  4. **Benign:** Low Drift & Low Importance
- On-demand local instance SHAP waterfall/bar explanations for selected individual predictions.
- Transparently explains when non-tree models are unsupported.

### G. Autonomous Health Rating & Evidence-Based Recommendations
- Composite Health Score (0-100) dynamically weighted across Quality, Drift, Prediction Drift, Performance, and Confidence.
- Documented calculation explanation formula in UI with transparent component contributions.
- Automatic root-cause isolation identifying primary bottleneck and culprit features.
- Structured alerts and prioritized engineering playbooks (Data Engineering, Model Retraining, Recalibration, Fallback).

---

## 6. Installation & Execution

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Virtual environment or package manager

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Automated Unit Tests
```bash
python -m unittest discover -s tests -p "test_*.py"
```

### 3. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
The application will automatically launch in your default web browser at `http://localhost:8501`.

---

## 7. Current Implemented Datasets & Demonstration Scenarios

The platform includes three deterministic production datasets to demonstrate diverse operational scenarios:

| Dataset Version | Operational Scenario | Observed System Behavior | Health Score | Status |
| :--- | :--- | :--- | :--- | :--- |
| **`current_v1`** | **Week 1 Production Traffic** | Normal traffic, stable distributions, high performance. | **~93.8** | 🟢 **HEALTHY** |
| **`current_v2`** | **Month 3 Production Traffic** | Price increase & support ticket surge trigger covariate & prediction drift. | **~33.7** | 🔴 **CRITICAL** |
| **`current_v3`** | **Month 6 Production Traffic** | Corrupted inputs: missing values, extreme outliers (age 999), unseen categories. | **~0.0** | 🔴 **CRITICAL** |

Users can easily switch between these scenarios via **Dataset Management** and click **Run Full Audit** to observe instant platform telemetry.

---

## 8. Current Limitations & Future Work

- **Streaming Ingestion:** Current implementation is micro-batch / dataset-oriented. Future iterations can integrate Apache Kafka or Redis streams for continuous real-time sliding windows.
- **Model Frameworks:** Currently optimized for scikit-learn tabular pipelines. Future expansion will include PyTorch and TensorFlow deep learning embeddings drift.
- **Automated Retraining Webhooks:** Currently provides actionable playbooks; direct automated triggering of Airflow or Kubeflow retraining pipelines can be added as a plugin.
