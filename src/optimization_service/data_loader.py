import pandas as pd

from src.optimization_service.config import (
    DT_MODEL_RESULTS_FILE,
    RECOMMENDATION_CODES_COLUMN,
)


def load_dt_model_results(file_path=DT_MODEL_RESULTS_FILE):
    # Load DT model outputs with recommendation codes
    df = pd.read_excel(file_path)

    return df


def validate_dt_model_results(df):
    # Make sure recommendation codes exist
    if RECOMMENDATION_CODES_COLUMN not in df.columns:
        raise ValueError(
            f"Missing required column: {RECOMMENDATION_CODES_COLUMN}"
        )


def clean_dt_model_results(df):
    # Keep a clean copy for message generation
    df = df.copy()

    validate_dt_model_results(df)

    df[RECOMMENDATION_CODES_COLUMN] = df[RECOMMENDATION_CODES_COLUMN].fillna(
        "NO_ACTION")

    return df
