from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_OUTPUTS_DIR = BASE_DIR / "data" / "outputs"

# Final prediction file from dt_model
PREDICTION_RESULTS_FILE = DATA_OUTPUTS_DIR / \
    "dt_model_completed_session_predictions.xlsx"

# Classification columns
ACTUAL_LABEL_COLUMN = "actual_outcome_label"
PREDICTED_LABEL_COLUMN = "outcome_label"

LABEL_ORDER = ["success", "risky", "failure"]

# Actual vs predicted numeric output pairs
NUMERIC_OUTPUT_PAIRS = {
    "UF Removed (ml)": {
        "actual": "actual_UF_removed_ml",
        "predicted": "UF_removed_ml",
    },
    "Kt/V Estimated": {
        "actual": "actual_KtV_estimated",
        "predicted": "KtV_estimated",
    },
    "Post-dialysis Weight (kg)": {
        "actual": "actual_postdialysis_weight_kg",
        "predicted": "postdialysis_weight_kg",
    },
    "Clearance Rate (ml/min)": {
        "actual": "actual_clearance_rate_ml_min",
        "predicted": "clearance_rate_ml_min",
    },
    "Fouling Indicator (%)": {
        "actual": "actual_fouling_indicator_pct",
        "predicted": "fouling_indicator_pct",
    },
    "Dialyzer Performance Index": {
        "actual": "actual_dialyzer_performance_index",
        "predicted": "dialyzer_performance_index",
    },
}
