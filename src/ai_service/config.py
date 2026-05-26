from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"

AI_SERVICE_DIR = BASE_DIR / "src" / "ai_service"
AI_OUTPUTS_DIR = AI_SERVICE_DIR / "outputs"

DATA_FILE = RAW_DATA_DIR / "DT_Full_Session_15000_Records.xlsx"

TRAINED_REGRESSION_MODEL_FILE = AI_OUTPUTS_DIR / "session_regression_model.pkl"
TRAINED_CLASSIFICATION_MODEL_FILE = AI_OUTPUTS_DIR / \
    "session_classification_model.pkl"
SUCCESSFUL_REFERENCE_RANGES_FILE = AI_OUTPUTS_DIR / \
    "successful_session_reference_ranges.json"

# Inputs received by the AI service
INPUT_COLUMNS = [
    "session_id",
    "avg_blood_flow_rate_QB_ml_min",
    "dialysate_flow_rate_QD_ml_min",
    "avg_arterial_pressure_mmHg",
    "avg_venous_pressure_mmHg",
    "TMP_mmHg",
    "UF_rate_ml_hr",
    "UF_goal_ml",
    "delivered_TT",
    "predialysis_weight_kg",
    "height_cm",
    "gender",
    "membrane_permeability_K",
]

# Numeric outputs predicted by the regression model
REGRESSION_OUTPUT_COLUMNS = [
    "UF_removed_ml",
    "KtV_estimated",
    "postdialysis_weight_kg",
    "clearance_rate_ml_min",
    "fouling_indicator_pct",
    "dialyzer_performance_index",
]

# Label predicted by the classification model
CLASSIFICATION_OUTPUT_COLUMN = "outcome_label"

ID_COLUMNS = ["session_id"]

CATEGORICAL_COLUMNS = ["gender"]

NUMERIC_COLUMNS = [
    "avg_blood_flow_rate_QB_ml_min",
    "dialysate_flow_rate_QD_ml_min",
    "avg_arterial_pressure_mmHg",
    "avg_venous_pressure_mmHg",
    "TMP_mmHg",
    "UF_rate_ml_hr",
    "UF_goal_ml",
    "delivered_TT",
    "predialysis_weight_kg",
    "height_cm",
    "membrane_permeability_K",
]

DERIVED_FEATURE_COLUMNS = [
    "planned_UF_rate_ml_hr",
    "UF_rate_to_goal_ratio",
    "pressure_risk_score",
    "BMI",
]

BASE_FEATURE_COLUMNS = (
    CATEGORICAL_COLUMNS
    + NUMERIC_COLUMNS
    + DERIVED_FEATURE_COLUMNS
)

PREDICTED_REGRESSION_OUTPUT_COLUMNS = [
    f"predicted_{column}"
    for column in REGRESSION_OUTPUT_COLUMNS
]

CLASSIFICATION_FEATURE_COLUMNS = (
    BASE_FEATURE_COLUMNS
    + PREDICTED_REGRESSION_OUTPUT_COLUMNS
)

# Controllable parameters that can be recommended for tuning
CONTROLLABLE_RECOMMENDATION_COLUMNS = [
    "avg_blood_flow_rate_QB_ml_min",
    "dialysate_flow_rate_QD_ml_min",
    "TMP_mmHg",
    "UF_rate_ml_hr",
    "delivered_TT",
]

# Outputs used to decide whether tuning is needed
RECOMMENDATION_OUTPUT_COLUMNS = [
    "UF_removed_ml",
    "KtV_estimated",
    "clearance_rate_ml_min",
    "fouling_indicator_pct",
    "dialyzer_performance_index",
]
