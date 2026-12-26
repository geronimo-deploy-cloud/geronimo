"""Kubeflow Pipelines (kfp v2) implementation of the 4-stage batch ML pipeline.

Demonstrates:
- `@dsl.component` and `@dsl.pipeline` authoring (each component runs in its own container)
- Typed artifact passing via `Input[Dataset]`, `Output[Dataset]`, `Input[Model]`,
  `Output[Model]`, and `Output[Metrics]`
- Compilation to KFP IR YAML (`compiled_pipeline.yaml`) via `kfp.compiler.Compiler`

Compile locally:
    python poc/orchestrator-comparison/kubeflow/pipeline.py

Note on recurring schedule (`0 6 * * *` daily at 06:00 UTC):
    KFP v2 does NOT embed schedules in `compiled_pipeline.yaml`. Schedules are
    attached at submission time via `kfp.Client.create_recurring_run(...)`
    (which uses a 6-field cron expression including seconds: `"0 0 6 * * *"`).
"""

from pathlib import Path

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

BASE_IMAGE = "python:3.11-slim"
COMMON_PACKAGES = ["pandas>=2.0.0", "scikit-learn>=1.3.0", "pyarrow>=14.0.0", "joblib>=1.3.0"]
TARGET_SCHEDULE_5FIELD = "0 6 * * *"
TARGET_SCHEDULE_KFP_CRON = "0 0 6 * * *"


@dsl.component(base_image=BASE_IMAGE, packages_to_install=COMMON_PACKAGES)
def load_data(raw_dataset: Output[Dataset]) -> None:
    """Stage 1: Load iris dataset (stands in for a CloudNativePG SELECT)."""
    from sklearn.datasets import load_iris

    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.to_parquet(raw_dataset.path, index=False)
    raw_dataset.metadata["format"] = "parquet"
    raw_dataset.metadata["row_count"] = len(df)
    raw_dataset.metadata["source"] = "sklearn.datasets.load_iris"


@dsl.component(base_image=BASE_IMAGE, packages_to_install=COMMON_PACKAGES)
def featurize(
    raw_dataset: Input[Dataset],
    features_dataset: Output[Dataset],
    scaler_artifact: Output[Model],
) -> None:
    """Stage 2: Fit StandardScaler and emit transformed DataFrame + joblib scaler."""
    import joblib
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    target_col = "target"
    df = pd.read_parquet(raw_dataset.path)
    feature_cols = [c for c in df.columns if c != target_col]

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df[feature_cols])

    features_df = pd.DataFrame(scaled_values, columns=feature_cols, index=df.index)
    features_df[target_col] = df[target_col].values

    features_df.to_parquet(features_dataset.path, index=False)
    features_dataset.metadata["format"] = "parquet"
    features_dataset.metadata["row_count"] = len(features_df)

    joblib.dump(scaler, scaler_artifact.path)
    scaler_artifact.metadata["framework"] = "scikit-learn"
    scaler_artifact.metadata["artifact_type"] = "StandardScaler"
    scaler_artifact.metadata["serialization"] = "joblib"


@dsl.component(base_image=BASE_IMAGE, packages_to_install=COMMON_PACKAGES)
def train(
    features_dataset: Input[Dataset],
    model_artifact: Output[Model],
    metrics: Output[Metrics],
) -> float:
    """Stage 3: Train RandomForestClassifier and emit model + accuracy metric."""
    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    target_col = "target"
    df = pd.read_parquet(features_dataset.path)
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    accuracy = float(accuracy_score(y_test, model.predict(X_test)))

    joblib.dump(model, model_artifact.path)
    model_artifact.metadata["framework"] = "scikit-learn"
    model_artifact.metadata["estimator"] = "RandomForestClassifier"
    model_artifact.metadata["serialization"] = "joblib"

    metrics.log_metric("accuracy", accuracy)
    return accuracy


@dsl.component(base_image=BASE_IMAGE, packages_to_install=COMMON_PACKAGES)
def score(
    raw_dataset: Input[Dataset],
    scaler_artifact: Input[Model],
    model_artifact: Input[Model],
    predictions_dataset: Output[Dataset],
) -> None:
    """Stage 4: Load scaler + model, score batch, write predictions Parquet."""
    import joblib
    import pandas as pd

    target_col = "target"
    df = pd.read_parquet(raw_dataset.path)
    feature_cols = [c for c in df.columns if c != target_col]

    scaler = joblib.load(scaler_artifact.path)
    model = joblib.load(model_artifact.path)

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
            "actual_target": df[target_col].values,
            "prediction": preds,
            "confidence": probas.max(axis=1),
        }
    )
    result_df.to_parquet(predictions_dataset.path, index=False)
    predictions_dataset.metadata["format"] = "parquet"
    predictions_dataset.metadata["row_count"] = len(result_df)


@dsl.pipeline(
    name="gdc-batch-ml-pipeline",
    description=(
        "4-stage batch ML reference pipeline (load -> featurize -> train -> score). "
        f"Intended recurring schedule: {TARGET_SCHEDULE_5FIELD} UTC "
        f"(KFP recurring run cron: {TARGET_SCHEDULE_KFP_CRON})."
    ),
)
def batch_ml_pipeline() -> float:
    load_task = load_data()
    featurize_task = featurize(raw_dataset=load_task.outputs["raw_dataset"])
    train_task = train(features_dataset=featurize_task.outputs["features_dataset"])
    score(
        raw_dataset=load_task.outputs["raw_dataset"],
        scaler_artifact=featurize_task.outputs["scaler_artifact"],
        model_artifact=train_task.outputs["model_artifact"],
    )
    return train_task.outputs["Output"]


def compile_pipeline(output_path: Path | None = None) -> Path:
    target = output_path or (Path(__file__).resolve().parent / "compiled_pipeline.yaml")
    compiler.Compiler().compile(
        pipeline_func=batch_ml_pipeline,
        package_path=str(target),
    )
    return target


if __name__ == "__main__":
    compiled = compile_pipeline()
    print(f"Compiled KFP v2 pipeline to {compiled}")
