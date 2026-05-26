from src.dt_model.config import OUTPUTS_DIR, PREDICTION_OUTPUT_FILE
from src.dt_model.data_loader import load_sample_data, clean_sample_data
from src.dt_model.predictor import load_trained_models, predict_session_outputs


def main():
    # Create output folder if it does not exist
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load sample input data
    df = load_sample_data()
    clean_df = clean_sample_data(df)

    # Load trained AI models
    regression_model, classification_model = load_trained_models()

    # Predict missing session outputs
    completed_df = predict_session_outputs(
        clean_df,
        regression_model,
        classification_model,
    )

    # Save completed session records
    completed_df.to_excel(PREDICTION_OUTPUT_FILE, index=False)

    print("DT model prediction completed successfully.")
    print(f"Number of sessions processed: {len(completed_df)}")
    print(f"Output file saved to: {PREDICTION_OUTPUT_FILE}")

    print("\nSample predictions:")
    print(
        completed_df[
            [
                "session_id",
                "UF_removed_ml",
                "KtV_estimated",
                "postdialysis_weight_kg",
                "clearance_rate_ml_min",
                "fouling_indicator_pct",
                "dialyzer_performance_index",
                "outcome_label",
            ]
        ].head()
    )


if __name__ == "__main__":
    main()
