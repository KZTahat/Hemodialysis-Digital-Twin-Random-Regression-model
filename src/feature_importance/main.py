from src.feature_importance.config import (
    FEATURE_IMPORTANCE_OUTPUTS_DIR,
    REGRESSION_MODEL_FILE,
    CLASSIFICATION_MODEL_FILE,
    REGRESSION_IMPORTANCE_FILE,
    CLASSIFICATION_IMPORTANCE_FILE,
    REGRESSION_IMPORTANCE_CHART,
    CLASSIFICATION_IMPORTANCE_CHART,
)
from src.feature_importance.importance_calculator import (
    calculate_model_feature_importance,
)


def main():
    # Create output folder if it does not exist
    FEATURE_IMPORTANCE_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Calculate regression model feature importance
    regression_importance_df = calculate_model_feature_importance(
        model_file=REGRESSION_MODEL_FILE,
        excel_output_file=REGRESSION_IMPORTANCE_FILE,
        chart_output_file=REGRESSION_IMPORTANCE_CHART,
        title="Regression Model Feature Importance",
    )

    # Calculate classification model feature importance
    classification_importance_df = calculate_model_feature_importance(
        model_file=CLASSIFICATION_MODEL_FILE,
        excel_output_file=CLASSIFICATION_IMPORTANCE_FILE,
        chart_output_file=CLASSIFICATION_IMPORTANCE_CHART,
        title="Classification Model Feature Importance",
    )

    print("Feature importance calculation completed successfully.")

    print("\nTop regression model features:")
    print(regression_importance_df.head(10))

    print("\nTop classification model features:")
    print(classification_importance_df.head(10))

    print("\nOutput files saved to:")
    print(FEATURE_IMPORTANCE_OUTPUTS_DIR)


if __name__ == "__main__":
    main()
