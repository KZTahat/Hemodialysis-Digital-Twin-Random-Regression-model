import pandas as pd

from src.statistical_analysis.config import (
    PREDICTION_RESULTS_FILE,
    ACTUAL_LABEL_COLUMN,
    PREDICTED_LABEL_COLUMN,
    NUMERIC_OUTPUT_PAIRS,
)


def load_prediction_results(file_path=PREDICTION_RESULTS_FILE):
    # Load the completed DT model prediction results
    df = pd.read_excel(file_path)

    return df


def validate_prediction_results(df):
    # Validate classification columns
    required_columns = [
        ACTUAL_LABEL_COLUMN,
        PREDICTED_LABEL_COLUMN,
    ]

    # Validate numeric actual/predicted columns
    for pair in NUMERIC_OUTPUT_PAIRS.values():
        required_columns.append(pair["actual"])
        required_columns.append(pair["predicted"])

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def clean_prediction_results(df):
    # Keep a clean copy for analysis
    df = df.copy()

    validate_prediction_results(df)

    df = df.dropna()

    return df
