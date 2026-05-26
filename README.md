# AI-Based Digital Twin Framework for Hemodialysis Session Prediction

This project implements an AI-based Digital Twin framework for predicting hemodialysis session outputs and generating optimization-support recommendations. The system uses full-session input data to predict numerical session outputs, classify the final session outcome, and generate readable recommendation messages.

The current implementation is based on synthetic data and is intended as a prototype-level validation of the proposed framework.

---

## Project Structure

```text
DT_MODEL/
├── data/
│   ├── raw/
│   ├── processed/
│   └── outputs/
│
├── src/
│   ├── ai_service/
│   ├── dt_model/
│   ├── feature_importance/
│   ├── optimization_service/
│   └── statistical_analysis/
│
├── .gitignore
├── README.md
├── requirements.txt
└── run.md
```

---

## Services Overview

### 1. AI Service

The `ai_service` is responsible for training the machine-learning models used by the Digital Twin model. It reads the generated full-session dataset and trains two models:

- `RandomForestRegressor` for predicting numerical session outputs.
- `RandomForestClassifier` for predicting the final session outcome label.

The trained models are saved inside:

```text
src/ai_service/outputs/
```

---

### 2. Digital Twin Model Service

The `dt_model` service applies the trained AI models to new session input records. The input file contains only the session input parameters. The service predicts the missing outputs and saves a completed copy of the session records.

The service also calculates post-dialysis weight using the physical relationship:

```text
postdialysis_weight_kg = predialysis_weight_kg - (UF_removed_ml / 1000)
```

The completed prediction file is saved inside:

```text
data/outputs/
```

---

### 3. Feature Importance Service

The `feature_importance` service calculates feature importance values from the trained Random Forest models. It helps identify which input variables had the greatest effect on the regression and classification predictions.

The generated reports are saved as Excel files and charts inside:

```text
src/feature_importance/outputs/
```

---

### 4. Optimization Service

The `optimization_service` converts AI-generated recommendation codes into readable recommendation messages.

Example:

```text
TT+20
```

is converted into a message recommending extending the treatment time by approximately 20 minutes.

The optimization service only recommends changes to controllable parameters, such as UF rate, delivered treatment time, blood flow rate, dialysate flow rate, and TMP.

The final recommendation output is saved inside:

```text
data/outputs/
```

---

### 5. Statistical Analysis Service

The `statistical_analysis` service provides a Streamlit dashboard for evaluating the model results visually.

It compares actual outputs with predicted outputs and displays:

- Dataset summary
- Classification metrics
- Confusion matrix
- Regression metrics
- Actual vs predicted plots
- Error distribution charts

To run the dashboard:

```bash
streamlit run src/statistical_analysis/app.py
```

---

## Main Workflow

```text
1. Train AI models
   ↓
2. Run the Digital Twin model on sample session inputs
   ↓
3. Generate predicted outputs and outcome labels
   ↓
4. Generate recommendation codes
   ↓
5. Convert recommendation codes into readable messages
   ↓
6. Evaluate results using the statistical dashboard
```

---

## Recommended Run Order

### 1. Train the AI models

```bash
python -m src.ai_service.train_model
```

### 2. Run the Digital Twin model

```bash
python -m src.dt_model.main
```

### 3. Run the optimization service

```bash
python -m src.optimization_service.main
```

### 4. Generate feature importance reports

```bash
python -m src.feature_importance.main
```

### 5. Run the statistical dashboard

```bash
streamlit run src/statistical_analysis/app.py
```

---

## Project Goal

The goal of this project is to demonstrate how an AI-based Digital Twin can be used to represent the session-level behavior of hemodialysis treatment. The framework predicts session outputs, classifies session outcomes, and provides optimization-support recommendations based on controllable treatment parameters.

Future improvements may include using real clinical data, improving prediction accuracy, adding a clinician-facing dashboard, and combining AI prediction with explicit dialysis-related mathematical relationships.
