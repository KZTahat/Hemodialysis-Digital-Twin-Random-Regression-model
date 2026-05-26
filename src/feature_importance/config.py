from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent

AI_MODELS_DIR = BASE_DIR / "src" / "ai_service" / "outputs"
FEATURE_IMPORTANCE_DIR = BASE_DIR / "src" / "feature_importance"
FEATURE_IMPORTANCE_OUTPUTS_DIR = FEATURE_IMPORTANCE_DIR / "outputs"

# Trained model files
REGRESSION_MODEL_FILE = AI_MODELS_DIR / "session_regression_model.pkl"
CLASSIFICATION_MODEL_FILE = AI_MODELS_DIR / "session_classification_model.pkl"

# Output files
REGRESSION_IMPORTANCE_FILE = FEATURE_IMPORTANCE_OUTPUTS_DIR / \
    "regression_feature_importance.xlsx"
CLASSIFICATION_IMPORTANCE_FILE = FEATURE_IMPORTANCE_OUTPUTS_DIR / \
    "classification_feature_importance.xlsx"

REGRESSION_IMPORTANCE_CHART = FEATURE_IMPORTANCE_OUTPUTS_DIR / \
    "regression_feature_importance.png"
CLASSIFICATION_IMPORTANCE_CHART = FEATURE_IMPORTANCE_OUTPUTS_DIR / \
    "classification_feature_importance.png"
