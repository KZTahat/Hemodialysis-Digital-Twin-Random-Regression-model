import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.statistical_analysis.config import (
    ACTUAL_LABEL_COLUMN,
    PREDICTED_LABEL_COLUMN,
    LABEL_ORDER,
    NUMERIC_OUTPUT_PAIRS,
)


def calculate_classification_metrics(df):
    # Calculate classification performance
    actual = df[ACTUAL_LABEL_COLUMN]
    predicted = df[PREDICTED_LABEL_COLUMN]

    metrics = {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, average="weighted", zero_division=0),
        "Recall": recall_score(actual, predicted, average="weighted", zero_division=0),
        "F1 Score": f1_score(actual, predicted, average="weighted", zero_division=0),
    }

    return metrics


def calculate_confusion_matrix(df):
    # Build confusion matrix for actual vs predicted labels
    actual = df[ACTUAL_LABEL_COLUMN]
    predicted = df[PREDICTED_LABEL_COLUMN]

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=LABEL_ORDER,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in LABEL_ORDER],
        columns=[f"Predicted {label}" for label in LABEL_ORDER],
    )

    return matrix_df


def calculate_regression_metrics(df):
    # Calculate numeric prediction metrics for each output
    rows = []

    for output_name, columns in NUMERIC_OUTPUT_PAIRS.items():
        actual = df[columns["actual"]]
        predicted = df[columns["predicted"]]

        mae = mean_absolute_error(actual, predicted)
        mse = mean_squared_error(actual, predicted)
        rmse = mse ** 0.5
        r2 = r2_score(actual, predicted)

        rows.append(
            {
                "Output": output_name,
                "MAE": mae,
                "RMSE": rmse,
                "R2 Score": r2,
            }
        )

    return pd.DataFrame(rows)
