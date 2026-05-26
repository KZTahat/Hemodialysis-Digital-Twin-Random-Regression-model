import pandas as pd

from src.ai_service.config import (
    DATA_FILE,
    INPUT_COLUMNS,
    REGRESSION_OUTPUT_COLUMNS,
    CLASSIFICATION_OUTPUT_COLUMN,
)


def load_training_data(file_path=DATA_FILE):
    # Load the full-session dataset
    df = pd.read_excel(file_path)

    return df


def validate_training_data(df):
    # Validate that all required columns exist
    required_columns = (
        INPUT_COLUMNS
        + REGRESSION_OUTPUT_COLUMNS
        + [CLASSIFICATION_OUTPUT_COLUMN]
    )

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def clean_training_data(df):
    # Keep a copy to avoid changing the original data frame
    df = df.copy()

    validate_training_data(df)

    # Keep only the columns needed for training
    selected_columns = (
        INPUT_COLUMNS
        + REGRESSION_OUTPUT_COLUMNS
        + [CLASSIFICATION_OUTPUT_COLUMN]
    )

    df = df[selected_columns]

    # Remove rows with missing values
    df = df.dropna()

    return df