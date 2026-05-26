import joblib
import pandas as pd
import matplotlib.pyplot as plt

from src.feature_importance.config import (
    REGRESSION_MODEL_FILE,
    CLASSIFICATION_MODEL_FILE,
)


def load_trained_model(model_file):
    # Load trained model pipeline
    return joblib.load(model_file)


def get_feature_names_from_pipeline(model_pipeline):
    # Get feature names after preprocessing
    preprocessor = model_pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    clean_feature_names = [
        feature_name
        .replace("gender_encoder__", "")
        .replace("numeric_features__", "")
        for feature_name in feature_names
    ]

    return clean_feature_names


def get_feature_importance(model_pipeline):
    # Extract feature importance from the Random Forest model
    feature_names = get_feature_names_from_pipeline(model_pipeline)

    random_forest_model = model_pipeline.named_steps["model"]
    importance_values = random_forest_model.feature_importances_

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance_values,
        }
    )

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False,
    ).reset_index(drop=True)

    return importance_df


def save_feature_importance(importance_df, output_file):
    # Save feature importance values to Excel
    importance_df.to_excel(output_file, index=False)


def save_feature_importance_chart(importance_df, output_file, title, top_n=15):
    # Save bar chart for top important features
    chart_df = importance_df.head(top_n).sort_values(
        by="importance",
        ascending=True,
    )

    plt.figure(figsize=(10, 7))
    plt.barh(chart_df["feature"], chart_df["importance"])
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def calculate_model_feature_importance(model_file, excel_output_file, chart_output_file, title):
    # Calculate and save importance for one model
    model_pipeline = load_trained_model(model_file)

    importance_df = get_feature_importance(model_pipeline)

    save_feature_importance(importance_df, excel_output_file)
    save_feature_importance_chart(
        importance_df,
        chart_output_file,
        title,
    )

    return importance_df
