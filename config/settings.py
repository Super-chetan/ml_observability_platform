"""
Configuration settings and statistical heuristics for
Autonomous ML Model Observability & Drift Intelligence Platform.
All thresholds are configurable engineering heuristics rather than universal laws.
"""

from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "config"
CORE_DIR = BASE_DIR / "core"
DATA_DIR = BASE_DIR / "data"
DEMO_DATA_DIR = DATA_DIR / "demo"
REFERENCE_DATA_DIR = DATA_DIR / "reference"
CURRENT_DATA_DIR = DATA_DIR / "current"
ML_DIR = BASE_DIR / "ml"
DATABASE_PATH = BASE_DIR / "observability.db"

# Ensure data directories exist
for folder in [DEMO_DATA_DIR, REFERENCE_DATA_DIR, CURRENT_DATA_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Quality Check Thresholds
MISSING_VALUE_WARNING_RATIO = 0.01   # 1% nulls triggers warning
MISSING_VALUE_CRITICAL_RATIO = 0.05  # 5% nulls triggers critical failure
DUPLICATE_ROW_WARNING_RATIO = 0.02   # 2% duplicates triggers warning
OUTLIER_IQR_MULTIPLIER = 1.5         # standard Tukey fence
OUTLIER_RATIO_WARNING = 0.05        # >5% outliers triggers warning

# ========================================================
# Statistical Drift Thresholds & Heuristics
# ========================================================
# Population Stability Index (PSI) industry heuristics:
# PSI < 0.1: No significant change
# 0.1 <= PSI < 0.2: Moderate drift
# PSI >= 0.2: Significant drift
PSI_MODERATE_THRESHOLD = 0.10
PSI_SEVERE_THRESHOLD = 0.20

# Statistical hypothesis testing alpha (significance) thresholds:
KS_P_VALUE_THRESHOLD = 0.05
CHI2_P_VALUE_THRESHOLD = 0.05

# Jensen-Shannon Divergence heuristics:
JS_MODERATE_THRESHOLD = 0.10
JS_SEVERE_THRESHOLD = 0.20

# Wasserstein Relative Distance threshold
WASSERSTEIN_REL_THRESHOLD = 0.15

# Standardized Drift Status Labels
STATUS_NO_DRIFT = "No significant drift"
STATUS_MODERATE_DRIFT = "Moderate drift"
STATUS_SIGNIFICANT_DRIFT = "Significant drift"

# Standardized Drift Severity Labels
SEVERITY_LOW = "Low"
SEVERITY_MODERATE = "Moderate"
SEVERITY_SIGNIFICANT = "Significant"

# ========================================================
# Performance Degradation Thresholds
# ========================================================
# Classification degradation (F1 / Accuracy absolute drop):
PERFORMANCE_DEGRADATION_WARNING = 0.05   # 5% drop
PERFORMANCE_DEGRADATION_CRITICAL = 0.15  # 15% drop

# Regression degradation (MAE / RMSE relative increase, R2 drop):
REGRESSION_MAE_REL_WARNING = 0.10        # 10% increase in error
REGRESSION_MAE_REL_CRITICAL = 0.25       # 25% increase in error
REGRESSION_R2_DROP_WARNING = 0.05        # 0.05 drop in R²
REGRESSION_R2_DROP_CRITICAL = 0.15       # 0.15 drop in R²

# ========================================================
# Confidence Monitoring Thresholds
# ========================================================
LOW_CONFIDENCE_PROB_THRESHOLD = 0.60     # Cutoff below which prediction is uncertain
LOW_CONFIDENCE_RATIO_WARNING = 0.15      # >15% uncertain predictions triggers warning
CONFIDENCE_DROP_WARNING = 0.05           # 5% drop in mean confidence triggers warning

# ========================================================
# Health Score Weights (Documented Methodology)
# ========================================================
# Supervised with probabilities (Default full stack)
HEALTH_WEIGHTS_SUPERVISED = {
    "data_quality": 0.25,
    "feature_drift": 0.30,
    "prediction_drift": 0.15,
    "performance": 0.20,
    "confidence": 0.10,
}

# Unsupervised (No ground truth labels in current dataset)
HEALTH_WEIGHTS_UNSUPERVISED = {
    "data_quality": 0.30,
    "feature_drift": 0.35,
    "prediction_drift": 0.20,
    "performance": 0.00,  # Excluded
    "confidence": 0.15,
}

# Supervised without probabilities (Estimators without predict_proba)
HEALTH_WEIGHTS_NO_PROBABILITIES = {
    "data_quality": 0.25,
    "feature_drift": 0.35,
    "prediction_drift": 0.15,
    "performance": 0.25,
    "confidence": 0.00,  # Excluded
}

# Unsupervised without probabilities
HEALTH_WEIGHTS_UNSUPERVISED_NO_PROB = {
    "data_quality": 0.40,
    "feature_drift": 0.40,
    "prediction_drift": 0.20,
    "performance": 0.00,
    "confidence": 0.00,
}

# Health Score Status Cutoffs
HEALTH_SCORE_HEALTHY = 85.0
HEALTH_SCORE_WARNING = 65.0
