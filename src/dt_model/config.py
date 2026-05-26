from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
SAMPLE_DATA_DIR = RAW_DATA_DIR / "sample_file"
OUTPUTS_DIR = BASE_DIR / "data" / "outputs"

AI_MODELS_DIR = BASE_DIR / "src" / "ai_service" / "outputs"

# Sample input file
SAMPLE_INPUT_FILE = SAMPLE_DATA_DIR / \
    "DT_Statistical_300_Sessions.xlsx"

# Trained AI artifacts
REGRESSION_MODEL_FILE = AI_MODELS_DIR / "session_regression_model.pkl"
CLASSIFICATION_MODEL_FILE = AI_MODELS_DIR / "session_classification_model.pkl"
SUCCESSFUL_REFERENCE_RANGES_FILE = AI_MODELS_DIR / \
    "successful_session_reference_ranges.json"

# Final prediction output file
PREDICTION_OUTPUT_FILE = OUTPUTS_DIR / \
    "dt_model_completed_session_predictions.xlsx"

# Inputs expected by the trained models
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

# Testing-only column, not used for prediction
REAL_OUTCOME_COLUMN = "real_outcome_label"

# Normalized recommendation weights based on feature-importance analysis
RECOMMENDATION_WEIGHTS = {
    "UFR": 1.00,
    "TT": 0.60,
    "TMP": 0.30,
    "QB": 0.18,
    "QD": 0.15,
}

# Recommendation filtering
MAX_RECOMMENDATION_CODES = 2
MIN_RECOMMENDATION_SCORE = 0.20
