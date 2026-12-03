"""
Data transfer objects and schema definitions for ML Observability Platform.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
from datetime import datetime


@dataclass
class ModelMetadata:
    id: str
    name: str
    model_type: str
    task_type: str  # "classification" or "regression"
    version: str
    description: str
    model_file_path: str
    feature_names: List[str]
    target_column: Optional[str]
    reference_dataset_id: Optional[str] = None
    baseline_metrics: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    status: str = "active"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetMetadata:
    id: str
    name: str
    filename: str
    dataset_type: str  # "reference" or "current"
    version: str       # e.g. "reference_v1", "current_v1"
    file_path: str
    row_count: int
    column_count: int
    feature_names: List[str]
    numerical_features: List[str]
    categorical_features: List[str]
    target_column: Optional[str]
    missing_count: int
    is_active: bool = False
    is_demo: bool = False
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QualityCheckResult:
    feature: str
    metric: str
    reference_value: Any
    current_value: Any
    severity: str  # "low", "medium", "high", "critical"
    status: str    # "pass", "warning", "fail"
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FeatureDriftResult:
    feature: str
    feature_type: str               # "numerical" or "categorical"
    drift_metric: str               # e.g. "KS Test & PSI" or "Chi-Square & PSI"
    metric_value: float             # primary score (e.g. PSI or KS stat)
    p_value: Optional[float]        # p-value where applicable
    severity: str                   # "Low", "Moderate", "Significant"
    interpretation: str             # Clear explanation of what the metric indicates
    drift_status: str               # "No significant drift", "Moderate drift", "Significant drift"
    psi_score: float = 0.0
    ks_statistic: Optional[float] = None
    ks_p_value: Optional[float] = None
    chi2_statistic: Optional[float] = None
    chi2_p_value: Optional[float] = None
    js_divergence: Optional[float] = None
    wasserstein_distance: Optional[float] = None
    is_drifted: bool = False
    drift_level: str = "none"       # "none", "moderate", "severe" (backward compatibility)
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PredictionDriftResult:
    task_type: str                  # "classification" or "regression"
    drift_status: str               # "No significant drift", "Moderate drift", "Significant drift"
    severity: str                   # "Low", "Moderate", "Significant"
    interpretation: str
    prediction_psi: float
    probability_psi: Optional[float] = None
    ks_statistic: Optional[float] = None
    ks_p_value: Optional[float] = None
    reference_mean: float = 0.0
    current_mean: float = 0.0
    reference_median: float = 0.0
    current_median: float = 0.0
    reference_std: float = 0.0
    current_std: float = 0.0
    mean_abs_change: float = 0.0
    mean_pct_change: float = 0.0
    is_drifted: bool = False
    drift_level: str = "none"
    message: str = ""
    class_distribution: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PerformanceResult:
    task_type: str                  # "classification" or "regression"
    has_ground_truth: bool
    reference_metrics: Dict[str, float] = field(default_factory=dict)
    current_metrics: Dict[str, float] = field(default_factory=dict)
    metric_deltas: Dict[str, float] = field(default_factory=dict)       # absolute change
    metric_pct_changes: Dict[str, float] = field(default_factory=dict)   # percentage change
    metric_statuses: Dict[str, str] = field(default_factory=dict)       # "Stable", "Degraded", "Improved"
    degraded_metrics: List[str] = field(default_factory=list)
    confusion_matrix_ref: Optional[List[List[int]]] = None
    confusion_matrix_curr: Optional[List[List[int]]] = None
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConfidenceResult:
    is_supported: bool              # False if regression or model has no predict_proba
    reference_mean_confidence: float = 0.0
    current_mean_confidence: float = 0.0
    reference_median_confidence: float = 0.0
    current_median_confidence: float = 0.0
    confidence_delta: float = 0.0
    low_confidence_ratio: float = 0.0
    mean_entropy: float = 0.0
    confidence_ks_p_value: Optional[float] = None
    is_drifted: bool = False
    status: str = "pass"
    severity: str = "Low"
    message: str = ""
    unsupported_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HealthScoreResult:
    overall_score: float
    status: str                     # "HEALTHY", "WARNING", "CRITICAL"
    component_scores: Dict[str, float]
    component_weights: Dict[str, float]
    weighted_contributions: Dict[str, float]
    penalties: List[Dict[str, Any]]
    calculation_explanation: str
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Alert:
    id: str
    run_id: str
    model_id: str
    timestamp: str
    severity: str                   # "INFO", "WARNING", "CRITICAL"
    category: str                   # "DATA_QUALITY", "DRIFT", "PERFORMANCE", "CONFIDENCE", "HEALTH"
    title: str
    description: str
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MonitoringRun:
    id: str
    model_id: str
    reference_dataset_id: str
    current_dataset_id: str
    timestamp: str
    health_score: float
    health_status: str
    quality_score: float
    drift_score: float
    performance_score: Optional[float]
    confidence_score: float
    details_json: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
