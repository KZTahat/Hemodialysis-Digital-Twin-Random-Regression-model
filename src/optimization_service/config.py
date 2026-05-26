from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_OUTPUTS_DIR = BASE_DIR / "data" / "outputs"

# Input from DT model
DT_MODEL_RESULTS_FILE = DATA_OUTPUTS_DIR / \
    "dt_model_completed_session_predictions.xlsx"

# Output from optimization service
OPTIMIZATION_RESULTS_FILE = DATA_OUTPUTS_DIR / \
    "optimization_recommendation_messages.xlsx"

RECOMMENDATION_CODES_COLUMN = "recommendation_codes"
