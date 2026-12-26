"""Standalone step entrypoint invoked by Argo Workflows DAG templates.

Each subcommand reads/writes explicit file paths mounted by Argo's artifact
repository (e.g., GCS bucket on GKE). For tabular datasets in GDC, any stage
can alternatively read/write CloudNativePG directly via psycopg/SQLAlchemy
(`pd.read_sql` / `df.to_sql`) while reserving GCS artifact passing strictly
for binary blobs (`scaler.joblib`, `model.joblib`).

Usage:
    python steps.py load --raw-out /tmp/work/raw_data.parquet
    python steps.py featurize --raw-in /tmp/work/raw_data.parquet \
        --features-out /tmp/work/features.parquet --scaler-out /tmp/work/scaler.joblib
    python steps.py train --features-in /tmp/work/features.parquet \
        --model-out /tmp/work/model.joblib --metrics-out /tmp/work/metrics.json \
        --accuracy-out /tmp/work/accuracy.txt
    python steps.py score --raw-in /tmp/work/raw_data.parquet \
        --scaler-in /tmp/work/scaler.joblib --model-in /tmp/work/model.joblib \
        --predictions-out /tmp/work/predictions.parquet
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

TARGET_COLUMN = "target"


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def cmd_load(args: argparse.Namespace) -> None:
    """Stage 1: Load iris dataset (stands in for a CloudNativePG SELECT)."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    _ensure_parent(args.raw_out)
    df.to_parquet(args.raw_out, index=False)


def cmd_featurize(args: argparse.Namespace) -> None:
    """Stage 2: Fit StandardScaler and persist features Parquet + joblib scaler."""
    df = pd.read_parquet(args.raw_in)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df[feature_cols])

    features_df = pd.DataFrame(scaled_values, columns=feature_cols, index=df.index)
    features_df[TARGET_COLUMN] = df[TARGET_COLUMN].values

    _ensure_parent(args.features_out)
    _ensure_parent(args.scaler_out)
    features_df.to_parquet(args.features_out, index=False)
    joblib.dump(scaler, args.scaler_out)


def cmd_train(args: argparse.Namespace) -> None:
    """Stage 3: Train RandomForestClassifier and persist model + metrics."""
    df = pd.read_parquet(args.features_in)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    accuracy = float(accuracy_score(y_test, model.predict(X_test)))

    _ensure_parent(args.model_out)
    _ensure_parent(args.metrics_out)
    joblib.dump(model, args.model_out)
    args.metrics_out.write_text(json.dumps({"accuracy": accuracy}, indent=2) + "\n")
    if args.accuracy_out:
        _ensure_parent(args.accuracy_out)
        args.accuracy_out.write_text(f"{accuracy:.6f}\n")


def cmd_score(args: argparse.Namespace) -> None:
    """Stage 4: Load scaler + model, score batch, write predictions Parquet."""
    df = pd.read_parquet(args.raw_in)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    scaler: StandardScaler = joblib.load(args.scaler_in)
    model: RandomForestClassifier = joblib.load(args.model_in)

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
    _ensure_parent(args.predictions_out)
    result_df.to_parquet(args.predictions_out, index=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Argo Workflows batch ML step runner")
    sub = parser.add_subparsers(dest="stage", required=True)

    p_load = sub.add_parser("load")
    p_load.add_argument("--raw-out", type=Path, required=True)
    p_load.set_defaults(func=cmd_load)

    p_feat = sub.add_parser("featurize")
    p_feat.add_argument("--raw-in", type=Path, required=True)
    p_feat.add_argument("--features-out", type=Path, required=True)
    p_feat.add_argument("--scaler-out", type=Path, required=True)
    p_feat.set_defaults(func=cmd_featurize)

    p_train = sub.add_parser("train")
    p_train.add_argument("--features-in", type=Path, required=True)
    p_train.add_argument("--model-out", type=Path, required=True)
    p_train.add_argument("--metrics-out", type=Path, required=True)
    p_train.add_argument("--accuracy-out", type=Path, default=None)
    p_train.set_defaults(func=cmd_train)

    p_score = sub.add_parser("score")
    p_score.add_argument("--raw-in", type=Path, required=True)
    p_score.add_argument("--scaler-in", type=Path, required=True)
    p_score.add_argument("--model-in", type=Path, required=True)
    p_score.add_argument("--predictions-out", type=Path, required=True)
    p_score.set_defaults(func=cmd_score)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
