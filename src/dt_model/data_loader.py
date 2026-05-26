import pandas as pd

from src.dt_model.config import SAMPLE_INPUT_FILE, INPUT_COLUMNS


def load_sample_data(file_path=SAMPLE_INPUT_FILE):
    # Load sample sessions that contain only model inputs
    df = pd.read_excel(file_path)

    return df


def validate_sample_data(df):
    # Make sure all required input columns exist
    missing_columns = [
        column for column in INPUT_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required input columns: {missing_columns}")


def clean_sample_data(df):
    # Keep a copy to avoid changing the original dataframe
    df = df.copy()

    validate_sample_data(df)

    # Remove empty rows
    df = df.dropna(subset=INPUT_COLUMNS)

    return df
