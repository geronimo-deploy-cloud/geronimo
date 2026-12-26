"""Plain-Python 4-stage batch ML reference pipeline (no geronimo imports).

Simulates a recurring daily batch job (target schedule: ``0 6 * * *``, UTC)
operating on tabular data backed by CloudNativePG (represented here by
``sklearn.datasets.load_iris``) and writing serialized artifacts/predictions
to a local output directory (representing GCS / CloudNativePG outputs).

Usage:
    python pipeline.py
    python pipeline.py --output-dir ./output
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_SCHEDULE = "0 6 * * *"
TARGET_COLUMN = "target"


def load_data(output_dir: Path) -> Path:
    """Stage 1: Load iris tabular dataset (stands in for a CloudNativePG SELECT)."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    raw_path = output_dir / "raw_data.parquet"
    df.to_parquet(raw_path, index=False)
    return raw_path


def featurize(raw_path: Path, output_dir: Path) -> tuple[Path, Path]:
    """Stage 2: Fit StandardScaler on numeric features and persist data + scaler."""
    df = pd.read_parquet(raw_path)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df[feature_cols])

    features_df = pd.DataFrame(scaled_values, columns=feature_cols, index=df.index)
    features_df[TARGET_COLUMN] = df[TARGET_COLUMN].values

    features_path = output_dir / "features.parquet"
    scaler_path = output_dir / "scaler.joblib"
    features_df.to_parquet(features_path, index=False)
    joblib.dump(scaler, scaler_path)
    return features_path, scaler_path


def train(features_path: Path, output_dir: Path) -> tuple[Path, Path, float]:
    """Stage 3: Train RandomForestClassifier and persist model + accuracy metric."""
    df = pd.read_parquet(features_path)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))

    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps({"accuracy": accuracy}, indent=2) + "\n")
    return model_path, metrics_path, accuracy


def score(
    raw_path: Path, scaler_path: Path, model_path: Path, output_dir: Path
) -> Path:
    """Stage 4: Load scaler + model, score batch, write predictions Parquet."""
    df = pd.read_parquet(raw_path)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    scaler: StandardScaler = joblib.load(scaler_path)
    model: RandomForestClassifier = joblib.load(model_path)

    X_scaled = pd.DataFrame(
        scaler.transform(df[feature_cols]),
        columns=feature_cols,
        index=df.index,
    )
    preds = model.predict(X_scaled)
    probas = model.predict_proba(X_scaled)

    result_df = pd.DataFrame(
        {
            "row_id": df.index,
            "actual_target": df[TARGET_COLUMN].values,
            "prediction": preds,
            "confidence": probas.max(axis=1),
        }
    )
    predictions_path = output_dir / "predictions.parquet"
    result_df.to_parquet(predictions_path, index=False)
    return predictions_path


def run_pipeline(output_dir: Path) -> dict[str, object]:
    """Execute all 4 stages sequentially and return artifact paths + metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = load_data(output_dir)
    features_path, scaler_path = featurize(raw_path, output_dir)
    model_path, metrics_path, accuracy = train(features_path, output_dir)
    predictions_path = score(raw_path, scaler_path, model_path, output_dir)
    return {
        "schedule": TARGET_SCHEDULE,
        "raw_data": str(raw_path),
        "features": str(features_path),
        "scaler": str(scaler_path),
        "model": str(model_path),
        "metrics": str(metrics_path),
        "predictions": str(predictions_path),
        "accuracy": accuracy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reference 4-stage batch ML pipeline")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
        help="Directory for serialized outputs (default: ./output next to script)",
    )
    args = parser.parse_args()
    summary = run_pipeline(args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
