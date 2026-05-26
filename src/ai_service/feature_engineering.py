import numpy as np


def add_derived_features(df):
    # Add features that help the models understand UF, pressure, and body profile
    df = df.copy()

    df["planned_UF_rate_ml_hr"] = df["UF_goal_ml"] / df["delivered_TT"]

    df["UF_rate_to_goal_ratio"] = (
        df["UF_rate_ml_hr"] / df["planned_UF_rate_ml_hr"]
    )

    df["pressure_risk_score"] = (
        abs(df["avg_arterial_pressure_mmHg"]) * 0.4
        + df["avg_venous_pressure_mmHg"] * 0.3
        + df["TMP_mmHg"] * 0.3
    )

    height_m = df["height_cm"] / 100
    df["BMI"] = df["predialysis_weight_kg"] / (height_m ** 2)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(0)

    return df
