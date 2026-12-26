"""Flytekit implementation of the 4-stage batch ML reference pipeline.

Demonstrates:
- `@task` and `@workflow` composition without any Geronimo SDK imports
- `StructuredDataset` (Parquet via pyarrow) for DataFrame handoff
- `FlyteFile` for binary artifacts (joblib scaler and model)
- `LaunchPlan` with `CronSchedule(schedule="0 6 * * *")` for daily 06:00 UTC runs

Local execution (no cluster required):
    pyflyte run poc/orchestrator-comparison/flyte/workflow.py batch_ml_workflow

Remote execution & tracking (example using FlyteRemote):
    from flytekit.remote import FlyteRemote
    from flytekit.configuration import Config

    remote = FlyteRemote(
        config=Config.for_endpoint("flyte.gdc.example.com"),
        default_project="gdc-tenant-a",
        default_domain="production",
    )
    execution = remote.execute(batch_ml_workflow, inputs={}, wait=True)
"""

from __future__ import annotations

import os
import tempfile
from typing import NamedTuple

import flytekit
import joblib
import pandas as pd
from flytekit import CronSchedule, LaunchPlan, task, workflow
from flytekit.types.file import FlyteFile
from flytekit.types.structured import StructuredDataset
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "target"


class FeaturizeOutput(NamedTuple):
    features: StructuredDataset
    scaler: FlyteFile


class TrainOutput(NamedTuple):
    model: FlyteFile
    accuracy: float


class WorkflowOutput(NamedTuple):
    predictions: StructuredDataset
    model: FlyteFile
    accuracy: float


@task
def load_data() -> StructuredDataset:
    """Stage 1: Load iris dataset as a StructuredDataset (stands in for CNPG SELECT)."""
    iris = load_iris(as_frame=True)
    return StructuredDataset(dataframe=iris.frame.copy())


@task
def featurize(raw_data: StructuredDataset) -> FeaturizeOutput:
    """Stage 2: Fit StandardScaler and emit scaled DataFrame + serialized scaler."""
    df = raw_data.open(pd.DataFrame).all()
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df[feature_cols])

    features_df = pd.DataFrame(scaled_values, columns=feature_cols, index=df.index)
    features_df[TARGET_COLUMN] = df[TARGET_COLUMN].values

    working_dir = flytekit.current_context().working_directory
    scaler_path = os.path.join(working_dir, "scaler.joblib")
    joblib.dump(scaler, scaler_path)

    return FeaturizeOutput(
        features=StructuredDataset(dataframe=features_df),
        scaler=FlyteFile(path=scaler_path),
    )


@task
def train(features: StructuredDataset) -> TrainOutput:
    """Stage 3: Train RandomForestClassifier and emit model artifact + accuracy."""
    df = features.open(pd.DataFrame).all()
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

    working_dir = flytekit.current_context().working_directory
    model_path = os.path.join(working_dir, "model.joblib")
    joblib.dump(model, model_path)

    return TrainOutput(
        model=FlyteFile(path=model_path),
        accuracy=accuracy,
    )


@task
def score(
    raw_data: StructuredDataset,
    scaler_file: FlyteFile,
    model_file: FlyteFile,
) -> StructuredDataset:
    """Stage 4: Load scaler + model, score batch, emit predictions StructuredDataset."""
    df = raw_data.open(pd.DataFrame).all()
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    scaler_local = scaler_file.download()
    model_local = model_file.download()
    scaler: StandardScaler = joblib.load(scaler_local)
    model: RandomForestClassifier = joblib.load(model_local)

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
    return StructuredDataset(dataframe=result_df)


@workflow
def batch_ml_workflow() -> WorkflowOutput:
    """4-stage batch ML workflow: load -> featurize -> train -> score."""
    raw_data = load_data()
    featurized = featurize(raw_data=raw_data)
    trained = train(features=featurized.features)
    predictions = score(
        raw_data=raw_data,
        scaler_file=featurized.scaler,
        model_file=trained.model,
    )
    return WorkflowOutput(
        predictions=predictions,
        model=trained.model,
        accuracy=trained.accuracy,
    )


daily_launch_plan = LaunchPlan.get_or_create(
    name="daily_batch_ml_launch_plan",
    workflow=batch_ml_workflow,
    schedule=CronSchedule(schedule="0 6 * * *"),
)


if __name__ == "__main__":
    # Convenience local execution without pyflyte CLI
    with tempfile.TemporaryDirectory() as tmpdir:
        output = batch_ml_workflow()
        preds_df = output.predictions.open(pd.DataFrame).all()
        print(f"accuracy={output.accuracy:.4f} rows={len(preds_df)} tmp={tmpdir}")
