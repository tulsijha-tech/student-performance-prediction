# Student Performance Prediction

An end-to-end beginner machine learning project that estimates a student's final mathematics grade (G3) using demographic, family, school and study-habit information.

## Important note about the target

This project intentionally excludes `G1` and `G2` (the first- and second-period grades). That makes the task closer to an early estimate using information available before those grades are known. Including G1/G2 can make scores look much better, but it changes the prediction question and can create an overly optimistic evaluation.

This is an educational project. It is not an official grading system and should not be used to make decisions about students.

## Dataset

- Source: UCI Machine Learning Repository, Student Performance dataset.
- File used: `student-mat.csv` (Mathematics subject).
- Target: `G3`, the final mathematics grade, on a 0–20 scale.
- The first run downloads the CSV into `data/`.

Dataset page: https://archive.ics.uci.edu/dataset/320/student+performance

## Project architecture

```text
student-performance-prediction/
├── app.py                 # Streamlit user interface
├── train.py               # Training entry point
├── requirements.txt       # Python dependencies
├── src/
│   ├── data.py            # Dataset download/loading
│   └── model.py           # Preprocessing, training, evaluation, saving
├── data/                  # Downloaded dataset (created automatically)
└── artifacts/             # Trained model and metadata (created automatically)
```

## Run locally

### 1. Create and activate a virtual environment

Windows:
```bash
py -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Train and evaluate models

```bash
python train.py
```

The script compares:
- DummyRegressor (simple baseline)
- Ridge Regression
- Random Forest Regressor

It reports MAE, RMSE and R² on a held-out test set, then saves the best non-baseline model to `artifacts/`.

### 4. Launch the web app

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501).

## Understanding the metrics

- **MAE:** Average absolute prediction error, in grade points. Lower is better.
- **RMSE:** Similar to MAE but penalizes large errors more. Lower is better.
- **R²:** How much variation the model explains relative to a simple mean baseline. Higher is generally better; it can be negative.

Do not report a model as "accurate" based on one metric alone. Compare it with the dummy baseline and explain limitations.

## What to improve next

1. Add cross-validation and report mean/std metrics.
2. Compare a Gradient Boosting model.
3. Inspect residuals and important features.
4. Add unit tests for data loading and prediction.
5. Add a reproducible experiment log.
6. Deploy the Streamlit app and link the demo here.

## Limitations

- The dataset is relatively small and comes from a particular educational context.
- Relationships in this dataset may not generalize to other schools, countries or cohorts.
- Predictions can reflect biases in the collected data.
- The model estimates association, not causation.
