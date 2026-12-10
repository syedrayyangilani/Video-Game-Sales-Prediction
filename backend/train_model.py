from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "vgsales.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42
FEATURES = ["Platform", "Year", "Genre", "Publisher"]
TARGET = "Global_Sales"

def main():
    df = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    df = df.drop_duplicates().copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    X, y = df[FEATURES].copy(), df[TARGET].astype(float).copy()

    numeric = ["Year"]
    categorical = ["Platform", "Genre", "Publisher"]
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10))
        ]), categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    y_train_log = np.log1p(y_train)

    candidates = {
        "Ridge Regression": Ridge(alpha=3.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=18, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=100, max_depth=18, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=1
        )
    }

    rows, fitted = [], {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train_log)
        pred = np.maximum(np.expm1(pipe.predict(X_test)), 0)
        rows.append({
            "model": name,
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2": float(r2_score(y_test, pred))
        })
        fitted[name] = pipe

    # A median baseline makes the benchmark more meaningful.
    baseline = DummyRegressor(strategy="median")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    base_pred = baseline.predict(np.zeros((len(y_test), 1)))
    rows.append({
        "model": "Median Baseline",
        "MAE": float(mean_absolute_error(y_test, base_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, base_pred))),
        "R2": float(r2_score(y_test, base_pred))
    })

    results = sorted(rows, key=lambda r: r["RMSE"])
    best_name = results[0]["model"]
    if best_name == "Median Baseline":
        # Never ship a non-feature baseline as the interactive model.
        feature_results = [r for r in results if r["model"] != "Median Baseline"]
        best_name = feature_results[0]["model"]
    best_pipe = fitted[best_name]

    artifact = {
        "pipeline": best_pipe,
        "model_name": best_name,
        "features": FEATURES,
        "target": TARGET,
        "target_transform": "log1p/expm1",
        "dataset_rows_after_cleaning": int(len(df)),
        "metrics": results,
        "random_state": RANDOM_STATE
    }
    joblib.dump(artifact, MODEL_DIR / "sales_model.joblib", compress=3)

    report = {
        "rows_after_cleaning": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_model": best_name,
        "metrics": results,
        "features": FEATURES,
        "target": TARGET,
        "note": "Metrics are from a random held-out split of historical records; they do not guarantee future-market performance."
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
