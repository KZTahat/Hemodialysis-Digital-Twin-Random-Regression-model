import json
import joblib
import pandas as pd

from src.dt_model.config import (
    REGRESSION_MODEL_FILE,
    CLASSIFICATION_MODEL_FILE,
    SUCCESSFUL_REFERENCE_RANGES_FILE,
    RECOMMENDATION_WEIGHTS,
    MAX_RECOMMENDATION_CODES,
    MIN_RECOMMENDATION_SCORE,
)
from src.ai_service.config import (
    BASE_FEATURE_COLUMNS,
    REGRESSION_OUTPUT_COLUMNS,
    PREDICTED_REGRESSION_OUTPUT_COLUMNS,
    CLASSIFICATION_OUTPUT_COLUMN,
)
from src.ai_service.feature_engineering import add_derived_features


def load_trained_models():
    # Load trained AI models from ai_service outputs
    regression_model = joblib.load(REGRESSION_MODEL_FILE)
    classification_model = joblib.load(CLASSIFICATION_MODEL_FILE)

    return regression_model, classification_model


def load_successful_reference_ranges():
    # Load safe ranges learned from successful sessions
    with open(SUCCESSFUL_REFERENCE_RANGES_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def calculate_physical_postdialysis_weight(predialysis_weight_kg, UF_removed_ml):
    # Calculate post-dialysis weight using the physical relationship
    return round(predialysis_weight_kg - (UF_removed_ml / 1000), 2)


def build_classifier_input(X_base, regression_predictions):
    # Add predicted numeric outputs as classifier features
    regression_predictions_df = pd.DataFrame(
        regression_predictions,
        columns=PREDICTED_REGRESSION_OUTPUT_COLUMNS,
        index=X_base.index,
    )

    return pd.concat([X_base.copy(), regression_predictions_df], axis=1)


def calculate_distance_ratio(current_value, target_value):
    # Estimate how far a value is from the successful-session median
    if target_value == 0:
        return 0

    return min(abs(target_value - current_value) / abs(target_value), 1)


def add_candidate(candidates, code, parameter, score):
    # Add recommendation code only if it has meaningful impact
    if score >= MIN_RECOMMENDATION_SCORE:
        candidates.append(
            {
                "code": code,
                "parameter": parameter,
                "score": score,
            }
        )


def keep_best_candidate_per_parameter(candidates):
    # Avoid conflicting recommendations for the same parameter
    best_candidates = {}

    for candidate in candidates:
        parameter = candidate["parameter"]

        if parameter not in best_candidates:
            best_candidates[parameter] = candidate
            continue

        if candidate["score"] > best_candidates[parameter]["score"]:
            best_candidates[parameter] = candidate

    return list(best_candidates.values())


def select_top_recommendation_codes(candidates, outcome_label=None):
    # Keep only the strongest recommendation codes
    if not candidates:
        if outcome_label == "risky":
            return "TT+10"

        if outcome_label == "failure":
            return "TT+20"

        return "NO_ACTION"

    candidates = keep_best_candidate_per_parameter(candidates)

    candidates = sorted(
        candidates,
        key=lambda item: item["score"],
        reverse=True,
    )

    top_candidates = candidates[:MAX_RECOMMENDATION_CODES]

    return ", ".join(candidate["code"] for candidate in top_candidates)


def generate_recommendation_codes(row, reference_ranges):
    # Generate weighted tuning codes only for important controllable parameters
    outcome_label = row[CLASSIFICATION_OUTPUT_COLUMN]

    if outcome_label == "success":
        return "NO_ACTION"

    candidates = []

    qb_ref = reference_ranges["avg_blood_flow_rate_QB_ml_min"]
    qd_ref = reference_ranges["dialysate_flow_rate_QD_ml_min"]
    tmp_ref = reference_ranges["TMP_mmHg"]
    ufr_ref = reference_ranges["UF_rate_ml_hr"]
    tt_ref = reference_ranges["delivered_TT"]

    ktv_ref = reference_ranges["KtV_estimated"]
    clearance_ref = reference_ranges["clearance_rate_ml_min"]
    fouling_ref = reference_ranges["fouling_indicator_pct"]
    dpi_ref = reference_ranges["dialyzer_performance_index"]

    UF_achievement_ratio = row["UF_removed_ml"] / row["UF_goal_ml"]

    low_uf_severity = max(0, 0.90 - UF_achievement_ratio)

    low_ktv_severity = (
        max(0, ktv_ref["p25"] - row["KtV_estimated"])
        / max(ktv_ref["p25"], 1)
    )

    low_clearance_severity = (
        max(0, clearance_ref["p25"] - row["clearance_rate_ml_min"])
        / max(clearance_ref["p25"], 1)
    )

    high_fouling_severity = (
        max(0, row["fouling_indicator_pct"] - fouling_ref["p75"])
        / max(fouling_ref["p75"], 1)
    )

    low_performance_severity = (
        max(0, dpi_ref["p25"] - row["dialyzer_performance_index"])
        / max(dpi_ref["p25"], 1)
    )

    # UF rate has the strongest model importance, so use it first when UF target is weak
    if low_uf_severity > 0 and row["UF_rate_ml_hr"] < ufr_ref["median"]:
        delta = round(ufr_ref["median"] - row["UF_rate_ml_hr"])

        distance_ratio = calculate_distance_ratio(
            row["UF_rate_ml_hr"],
            ufr_ref["median"],
        )

        score = RECOMMENDATION_WEIGHTS["UFR"] * (
            low_uf_severity + distance_ratio
        )

        if delta >= 25:
            add_candidate(candidates, f"UFR+{delta}", "UFR", score)

    # Treatment time can improve UF achievement and adequacy
    if (
        low_uf_severity > 0
        or low_ktv_severity > 0
        or low_clearance_severity > 0
    ) and row["delivered_TT"] < tt_ref["median"]:
        delta_minutes = round((tt_ref["median"] - row["delivered_TT"]) * 60)

        distance_ratio = calculate_distance_ratio(
            row["delivered_TT"],
            tt_ref["median"],
        )

        score = RECOMMENDATION_WEIGHTS["TT"] * (
            low_uf_severity
            + low_ktv_severity
            + low_clearance_severity
            + distance_ratio
        )

        if delta_minutes >= 5:
            add_candidate(candidates, f"TT+{delta_minutes}", "TT", score)

    # TMP is recommended only when pressure/fouling/performance issue is present
    if (
        high_fouling_severity > 0
        or low_performance_severity > 0
    ) and row["TMP_mmHg"] > tmp_ref["median"]:
        delta = round(row["TMP_mmHg"] - tmp_ref["median"])

        distance_ratio = calculate_distance_ratio(
            row["TMP_mmHg"],
            tmp_ref["median"],
        )

        score = RECOMMENDATION_WEIGHTS["TMP"] * (
            high_fouling_severity
            + low_performance_severity
            + distance_ratio
        )

        if delta >= 5:
            add_candidate(candidates, f"TMP-{delta}", "TMP", score)

    # Blood flow is lower priority, used only if clearance/Kt/V are weak
    if (
        low_ktv_severity > 0
        or low_clearance_severity > 0
    ) and row["avg_blood_flow_rate_QB_ml_min"] < qb_ref["median"]:
        delta = round(
            qb_ref["median"] - row["avg_blood_flow_rate_QB_ml_min"]
        )

        distance_ratio = calculate_distance_ratio(
            row["avg_blood_flow_rate_QB_ml_min"],
            qb_ref["median"],
        )

        score = RECOMMENDATION_WEIGHTS["QB"] * (
            low_ktv_severity
            + low_clearance_severity
            + distance_ratio
        )

        if delta >= 10:
            add_candidate(candidates, f"QB+{delta}", "QB", score)

    # Dialysate flow is lower priority, used only if clearance/Kt/V are weak
    if (
        low_ktv_severity > 0
        or low_clearance_severity > 0
    ) and row["dialysate_flow_rate_QD_ml_min"] < qd_ref["median"]:
        delta = round(
            qd_ref["median"] - row["dialysate_flow_rate_QD_ml_min"]
        )

        distance_ratio = calculate_distance_ratio(
            row["dialysate_flow_rate_QD_ml_min"],
            qd_ref["median"],
        )

        score = RECOMMENDATION_WEIGHTS["QD"] * (
            low_ktv_severity
            + low_clearance_severity
            + distance_ratio
        )

        if delta >= 20:
            add_candidate(candidates, f"QD+{delta}", "QD", score)

    return select_top_recommendation_codes(
        candidates,
        outcome_label=outcome_label,
    )


def predict_session_outputs(df, regression_model, classification_model):
    # Add the same derived features used during training
    reference_ranges = load_successful_reference_ranges()
    df_with_features = add_derived_features(df)

    # Use base inputs for numeric prediction
    X_base = df_with_features[BASE_FEATURE_COLUMNS]

    # Predict numeric outputs
    regression_predictions = regression_model.predict(X_base)

    regression_predictions_df = pd.DataFrame(
        regression_predictions,
        columns=REGRESSION_OUTPUT_COLUMNS,
        index=df.index,
    )

    completed_df = df.copy()

    # Add numeric predictions to the completed session record
    for column in REGRESSION_OUTPUT_COLUMNS:
        completed_df[column] = regression_predictions_df[column]

    # Always calculate post-dialysis weight using the physical relationship
    completed_df["postdialysis_weight_kg"] = completed_df.apply(
        lambda row: calculate_physical_postdialysis_weight(
            row["predialysis_weight_kg"],
            row["UF_removed_ml"],
        ),
        axis=1,
    )

    # Use corrected numeric outputs for classification
    regression_predictions_for_classifier = completed_df[
        REGRESSION_OUTPUT_COLUMNS
    ].values

    X_classifier = build_classifier_input(
        X_base,
        regression_predictions_for_classifier,
    )

    # Predict final outcome label
    completed_df[CLASSIFICATION_OUTPUT_COLUMN] = classification_model.predict(
        X_classifier
    )

    # Generate weighted recommendation codes for the optimization service
    completed_df["recommendation_codes"] = completed_df.apply(
        lambda row: generate_recommendation_codes(row, reference_ranges),
        axis=1,
    )

    return completed_df
