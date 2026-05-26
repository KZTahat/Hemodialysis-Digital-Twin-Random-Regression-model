import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.ai_service.config import (
    AI_OUTPUTS_DIR,
    TRAINED_REGRESSION_MODEL_FILE,
    TRAINED_CLASSIFICATION_MODEL_FILE,
    SUCCESSFUL_REFERENCE_RANGES_FILE,
    REGRESSION_OUTPUT_COLUMNS,
    CLASSIFICATION_OUTPUT_COLUMN,
    CATEGORICAL_COLUMNS,
    BASE_FEATURE_COLUMNS,
    CLASSIFICATION_FEATURE_COLUMNS,
    PREDICTED_REGRESSION_OUTPUT_COLUMNS,
    CONTROLLABLE_RECOMMENDATION_COLUMNS,
    RECOMMENDATION_OUTPUT_COLUMNS,
)
from src.ai_service.data_loader import load_training_data, clean_training_data
from src.ai_service.feature_engineering import add_derived_features


def build_preprocessor(feature_columns):
    # Prepare categorical and numeric features
    categorical_features = [
        column for column in feature_columns
        if column in CATEGORICAL_COLUMNS
    ]

    numeric_features = [
        column for column in feature_columns
        if column not in CATEGORICAL_COLUMNS
    ]

    return ColumnTransformer(
        transformers=[
            ("gender_encoder", OneHotEncoder(
                handle_unknown="ignore"), categorical_features),
            ("numeric_features", "passthrough", numeric_features),
        ]
    )


def build_regression_model():
    # Build regression model for numeric session outputs
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(BASE_FEATURE_COLUMNS)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_classification_model():
    # Build classification model for outcome label
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(CLASSIFICATION_FEATURE_COLUMNS)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def build_classifier_input(X_base, regression_predictions):
    # Add predicted numeric outputs as classifier features
    regression_predictions_df = pd.DataFrame(
        regression_predictions,
        columns=PREDICTED_REGRESSION_OUTPUT_COLUMNS,
        index=X_base.index,
    )

    return pd.concat([X_base.copy(), regression_predictions_df], axis=1)


def evaluate_regression_model(model, X_test, y_test):
    # Evaluate numeric output predictions
    predictions = model.predict(X_test)

    print("\nRegression model evaluation:")
    print(
        f"Mean Absolute Error: {mean_absolute_error(y_test, predictions):.4f}")
    print(f"R2 Score: {r2_score(y_test, predictions):.4f}")


def evaluate_classification_model(model, X_test_classifier, y_test):
    # Evaluate outcome label predictions
    predictions = model.predict(X_test_classifier)

    print("\nClassification model evaluation:")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions))


def calculate_successful_reference_ranges(df):
    # Learn safe ranges from successful sessions
    success_df = df[df[CLASSIFICATION_OUTPUT_COLUMN] == "success"].copy()

    if success_df.empty:
        raise ValueError(
            "No successful sessions found to calculate reference ranges.")

    reference_columns = (
        CONTROLLABLE_RECOMMENDATION_COLUMNS
        + RECOMMENDATION_OUTPUT_COLUMNS
    )

    ranges = {}

    for column in reference_columns:
        ranges[column] = {
            "p25": round(float(success_df[column].quantile(0.25)), 3),
            "median": round(float(success_df[column].median()), 3),
            "p75": round(float(success_df[column].quantile(0.75)), 3),
        }

    return ranges


def save_successful_reference_ranges(reference_ranges):
    # Save successful-session safe ranges for recommendation code generation
    with open(SUCCESSFUL_REFERENCE_RANGES_FILE, "w", encoding="utf-8") as file:
        json.dump(reference_ranges, file, indent=4)

    print(
        f"Successful-session reference ranges: {SUCCESSFUL_REFERENCE_RANGES_FILE}")


def save_models(regression_model, classification_model):
    # Save trained models inside ai_service/outputs
    AI_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(regression_model, TRAINED_REGRESSION_MODEL_FILE)
    joblib.dump(classification_model, TRAINED_CLASSIFICATION_MODEL_FILE)

    print("\nModels saved successfully:")
    print(f"Regression model: {TRAINED_REGRESSION_MODEL_FILE}")
    print(f"Classification model: {TRAINED_CLASSIFICATION_MODEL_FILE}")


def main():
    # Load and prepare training data
    df = load_training_data()
    df = clean_training_data(df)
    df = add_derived_features(df)

    X_base = df[BASE_FEATURE_COLUMNS]
    y_regression = df[REGRESSION_OUTPUT_COLUMNS]
    y_classification = df[CLASSIFICATION_OUTPUT_COLUMN]

    X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = train_test_split(
        X_base,
        y_regression,
        y_classification,
        test_size=0.2,
        random_state=42,
        stratify=y_classification,
    )

    # Train and evaluate regression model
    regression_model = build_regression_model()
    regression_model.fit(X_train, y_reg_train)
    evaluate_regression_model(regression_model, X_test, y_reg_test)

    # Build realistic classifier training inputs using out-of-fold regression predictions
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_regression_predictions = cross_val_predict(
        build_regression_model(),
        X_train,
        y_reg_train,
        cv=cv.split(X_train, y_cls_train),
        n_jobs=None,
    )

    X_train_classifier = build_classifier_input(
        X_train, oof_regression_predictions)

    test_regression_predictions = regression_model.predict(X_test)
    X_test_classifier = build_classifier_input(
        X_test, test_regression_predictions)

    # Train and evaluate classification model
    classification_model = build_classification_model()
    classification_model.fit(X_train_classifier, y_cls_train)
    evaluate_classification_model(
        classification_model, X_test_classifier, y_cls_test)

    # Train final models on all data
    final_regression_model = build_regression_model()
    final_regression_model.fit(X_base, y_regression)

    final_oof_regression_predictions = cross_val_predict(
        build_regression_model(),
        X_base,
        y_regression,
        cv=cv.split(X_base, y_classification),
        n_jobs=None,
    )

    X_classifier_full = build_classifier_input(
        X_base, final_oof_regression_predictions)

    final_classification_model = build_classification_model()
    final_classification_model.fit(X_classifier_full, y_classification)

    # Save models and successful-session ranges
    reference_ranges = calculate_successful_reference_ranges(df)

    save_models(final_regression_model, final_classification_model)
    save_successful_reference_ranges(reference_ranges)


if __name__ == "__main__":
    main()
