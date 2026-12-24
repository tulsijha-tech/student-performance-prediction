from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "G3"
# G1 and G2 are deliberately excluded: the aim is to estimate the final grade
# before the first- and second-period grades are known.
DROP_COLUMNS = ["G1", "G2"]

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

def train_and_save(df: pd.DataFrame, artifact_dir: str = "artifacts"):
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must contain target column {TARGET!r}")

    X = df.drop(columns=[TARGET] + [c for c in DROP_COLUMNS if c in df.columns])
    y = df[TARGET].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Dummy baseline": DummyRegressor(strategy="mean"),
        "Ridge regression": Ridge(alpha=1.0),
        "Random forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
    }

    results = []
    best_name, best_pipeline, best_mae = None, None, float("inf")

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        r2 = r2_score(y_test, predictions)

        results.append({
            "model": name,
            "MAE": round(float(mae), 3),
            "RMSE": round(rmse, 3),
            "R2": round(float(r2), 3),
        })

        if name != "Dummy baseline" and mae < best_mae:
            best_name, best_pipeline, best_mae = name, pipeline, mae

    artifact_path = Path(artifact_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, artifact_path / "student_grade_model.joblib")

    metadata = {
        "best_model": best_name,
        "target": TARGET,
        "excluded_columns": DROP_COLUMNS,
        "feature_columns": X.columns.tolist(),
        "test_metrics": next(r for r in results if r["model"] == best_name),
    }
    (artifact_path / "metadata.json").write_text(json.dumps(metadata, indent=2))

    return pd.DataFrame(results), best_name, metadata
