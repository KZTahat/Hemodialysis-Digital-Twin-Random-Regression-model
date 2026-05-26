from src.optimization_service.config import (
    DATA_OUTPUTS_DIR,
    OPTIMIZATION_RESULTS_FILE,
    RECOMMENDATION_CODES_COLUMN,
)
from src.optimization_service.data_loader import (
    load_dt_model_results,
    clean_dt_model_results,
)
from src.optimization_service.recommendation_rules import (
    generate_recommendation_summary,
)


def main():
    # Create output folder if it does not exist
    DATA_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load DT model output
    df = load_dt_model_results()
    df = clean_dt_model_results(df)

    # Generate readable recommendation messages
    recommendation_results = df[RECOMMENDATION_CODES_COLUMN].apply(
        generate_recommendation_summary
    )

    df["recommendation_messages"] = recommendation_results.apply(
        lambda result: result["recommendation_messages"]
    )

    df["recommendation_priority"] = recommendation_results.apply(
        lambda result: result["recommendation_priority"]
    )

    df["recommendation_count"] = recommendation_results.apply(
        lambda result: result["recommendation_count"]
    )

    # Save optimization service output
    df.to_excel(OPTIMIZATION_RESULTS_FILE, index=False)

    print("Optimization service completed successfully.")
    print(f"Number of sessions processed: {len(df)}")
    print(f"Output file saved to: {OPTIMIZATION_RESULTS_FILE}")

    print("\nSample recommendation messages:")
    print(
        df[
            [
                "session_id",
                "outcome_label",
                "recommendation_codes",
                "recommendation_priority",
                "recommendation_messages",
            ]
        ].head()
    )


if __name__ == "__main__":
    main()
