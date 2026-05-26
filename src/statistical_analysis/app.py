import sys
from pathlib import Path

# Add project root to Python path so Streamlit can import src modules
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

import streamlit as st
import plotly.express as px

from src.statistical_analysis.config import (
    NUMERIC_OUTPUT_PAIRS,
    ACTUAL_LABEL_COLUMN,
    PREDICTED_LABEL_COLUMN,
)
from src.statistical_analysis.data_loader import (
    load_prediction_results,
    clean_prediction_results,
)
from src.statistical_analysis.metrics import (
    calculate_classification_metrics,
    calculate_confusion_matrix,
    calculate_regression_metrics,
)


st.set_page_config(
    page_title="DT Model Statistical Analysis",
    layout="wide",
)

st.title("DT Model Statistical Analysis Dashboard")

# Load data
df = load_prediction_results()
df = clean_prediction_results(df)

st.write("This dashboard compares actual outputs with predicted outputs from the DT model.")

# Main summary
st.subheader("Dataset Summary")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Sessions", len(df))

with col2:
    correct_predictions = (df[ACTUAL_LABEL_COLUMN] ==
                           df[PREDICTED_LABEL_COLUMN]).sum()
    st.metric("Correct Outcome Predictions", correct_predictions)

with col3:
    mismatches = (df[ACTUAL_LABEL_COLUMN] != df[PREDICTED_LABEL_COLUMN]).sum()
    st.metric("Outcome Mismatches", mismatches)


# Classification metrics
st.subheader("Classification Performance")

classification_metrics = calculate_classification_metrics(df)

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

with metric_col1:
    st.metric("Accuracy", f"{classification_metrics['Accuracy']:.3f}")

with metric_col2:
    st.metric("Precision", f"{classification_metrics['Precision']:.3f}")

with metric_col3:
    st.metric("Recall", f"{classification_metrics['Recall']:.3f}")

with metric_col4:
    st.metric("F1 Score", f"{classification_metrics['F1 Score']:.3f}")


# Confusion matrix
st.subheader("Actual vs Predicted Outcome Label")

confusion_df = calculate_confusion_matrix(df)

fig_confusion = px.imshow(
    confusion_df,
    text_auto=True,
    aspect="auto",
    title="Confusion Matrix",
)

st.plotly_chart(fig_confusion, use_container_width=True)


# Outcome distribution
st.subheader("Outcome Label Distribution")

distribution_col1, distribution_col2 = st.columns(2)

actual_distribution = df[ACTUAL_LABEL_COLUMN].value_counts().reset_index()
actual_distribution.columns = ["Outcome Label", "Count"]

predicted_distribution = df[PREDICTED_LABEL_COLUMN].value_counts(
).reset_index()
predicted_distribution.columns = ["Outcome Label", "Count"]

with distribution_col1:
    fig_actual_dist = px.bar(
        actual_distribution,
        x="Outcome Label",
        y="Count",
        title="Actual Outcome Distribution",
        text="Count",
    )
    st.plotly_chart(fig_actual_dist, use_container_width=True)

with distribution_col2:
    fig_predicted_dist = px.bar(
        predicted_distribution,
        x="Outcome Label",
        y="Count",
        title="Predicted Outcome Distribution",
        text="Count",
    )
    st.plotly_chart(fig_predicted_dist, use_container_width=True)


# Regression metrics
st.subheader("Numeric Output Prediction Metrics")

regression_metrics_df = calculate_regression_metrics(df)

st.dataframe(regression_metrics_df, use_container_width=True)

fig_r2 = px.bar(
    regression_metrics_df,
    x="Output",
    y="R2 Score",
    title="R2 Score by Numeric Output",
    text="R2 Score",
)
st.plotly_chart(fig_r2, use_container_width=True)

fig_mae = px.bar(
    regression_metrics_df,
    x="Output",
    y="MAE",
    title="Mean Absolute Error by Numeric Output",
    text="MAE",
)
st.plotly_chart(fig_mae, use_container_width=True)


# Actual vs predicted scatter plots
st.subheader("Actual vs Predicted Numeric Outputs")

selected_output = st.selectbox(
    "Select output to compare",
    list(NUMERIC_OUTPUT_PAIRS.keys()),
)

actual_column = NUMERIC_OUTPUT_PAIRS[selected_output]["actual"]
predicted_column = NUMERIC_OUTPUT_PAIRS[selected_output]["predicted"]

fig_scatter = px.scatter(
    df,
    x=actual_column,
    y=predicted_column,
    color=ACTUAL_LABEL_COLUMN,
    title=f"Actual vs Predicted: {selected_output}",
    labels={
        actual_column: f"Actual {selected_output}",
        predicted_column: f"Predicted {selected_output}",
    },
)

st.plotly_chart(fig_scatter, use_container_width=True)


# Error distribution
st.subheader("Prediction Error Distribution")

error_df = df.copy()
error_df["prediction_error"] = error_df[predicted_column] - \
    error_df[actual_column]
error_df["absolute_error"] = error_df["prediction_error"].abs()

error_col1, error_col2 = st.columns(2)

with error_col1:
    fig_error_hist = px.histogram(
        error_df,
        x="prediction_error",
        color=ACTUAL_LABEL_COLUMN,
        title=f"Prediction Error Distribution: {selected_output}",
    )
    st.plotly_chart(fig_error_hist, use_container_width=True)

with error_col2:
    fig_error_box = px.box(
        error_df,
        x=ACTUAL_LABEL_COLUMN,
        y="absolute_error",
        title=f"Absolute Error by Outcome: {selected_output}",
    )
    st.plotly_chart(fig_error_box, use_container_width=True)


# Mismatch table
st.subheader("Outcome Label Mismatches")

mismatch_df = df[df[ACTUAL_LABEL_COLUMN] != df[PREDICTED_LABEL_COLUMN]]

if len(mismatch_df) == 0:
    st.success("No outcome label mismatches found.")
else:
    st.write(f"Number of mismatches: {len(mismatch_df)}")
    st.dataframe(
        mismatch_df[
            [
                "session_id",
                ACTUAL_LABEL_COLUMN,
                PREDICTED_LABEL_COLUMN,
                "UF_removed_ml",
                "KtV_estimated",
                "clearance_rate_ml_min",
                "fouling_indicator_pct",
                "dialyzer_performance_index",
            ]
        ],
        use_container_width=True,
    )
