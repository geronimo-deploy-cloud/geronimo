# Kubernetes-Native Batch Orchestrator Comparison for GDC (GKE + CloudNativePG)

Hands-on comparison of **Flyte**, **Kubeflow Pipelines (`kfp` v2)**, and **Argo Workflows** implementing the same 4-stage batch ML pipeline (`load` → `featurize` → `train` → `score`, target schedule `0 6 * * *` UTC) without any legacy Geronimo SDK imports.

> **Scope note:** This document captures concrete evidence from the POC implementations in this directory to inform the follow-on GDC batch architecture ticket. It is **not** a final architectural commitment. No workflows were executed on a live GKE cluster or live CloudNativePG instance; GKE/Postgres operational facts reflect documented requirements alongside verified local SDK/artifact behavior.

## Test Environment & Verification Summary

| Item | Value |
|---|---|
| Python | 3.11.11 (isolated `uv` venvs) |
| Shared ML stack | `pandas==3.1.2`, `scikit-learn==1.9.1`, `pyarrow==27.0.0`, `joblib==1.6.0` |
| Flyte SDK | `flytekit==1.16.32` (**102 packages** resolved/installed; `protobuf==7.37.1`) |
| Kubeflow SDK | `kfp==2.18.3` (**46 packages** resolved/installed; `protobuf==6.33.6`) |
| Reference output parity | `accuracy = 0.9333333333333333` (reference, Flyte, and Argo CLI all matched); `predictions.parquet` identical across reference & Argo (`150` rows, `['row_id', 'actual_target', 'prediction', 'confidence']`) |
| Local verification executed | Reference `pipeline.py` ran cleanly (outputs: `raw_data.parquet` 4.6K, `features.parquet` 5.1K, `scaler.joblib` 999B, `model.joblib` 164K, `metrics.json` 37B, `predictions.parquet` 3.9K). Flyte ran end-to-end via `pyflyte run`. KFP compiled cleanly to `compiled_pipeline.yaml` (330 lines). Argo `steps.py` ran all 4 stages cleanly; both YAMLs parsed and passed structural DAG/schedule checks via PyYAML. |

---

## Summary Comparison Matrix

| Criterion | Flyte (`flytekit==1.16.32`) | Kubeflow Pipelines v2 (`kfp==2.18.3`) | Argo Workflows (`argoproj.io/v1alpha1`) |
|---|---|---|---|
| **1. Asset serialization & storage handoff** | Strong typed handoff: `StructuredDataset` auto-encodes/decodes DataFrames as Parquet (`file_format='parquet'`), `FlyteFile` wraps arbitrary binaries (`scaler.joblib`, `model.joblib`). All inter-task blobs go through Flyte's configured object store (GCS on GKE) + FlyteAdmin/DataCatalog metadata DB. Supports passing CNPG table refs as strings/params alongside GCS blobs, though Flyte still records every output URI in its own metadata store. | Loose typed labels: `system.Dataset@0.0.1`, `system.Model@0.0.1`, `system.Metrics@0.0.1` carry **no format enforcement** (`parquet` vs `csv` vs `joblib` is runtime convention via `.path` and `.metadata`). Every artifact is written to `pipeline_root` (GCS on GKE) and **mandatorily** logged in ML Metadata (MLMD). Pairs awkwardly with CNPG when you want CNPG to be the system of record because MLMD duplicates artifact lineage. | Explicit file-path contract (`archive: { none: {} }` + GCS `bucket`/`key` in manifests, or direct `pd.read_sql`/`df.to_sql` against CNPG passing only table/run_id string params). Zero forced metadata/artifact registry: GCS holds raw binary blobs (`scaler.joblib`, `model.joblib`) and CNPG holds structured tables/predictions/metrics without duplicate cataloging. |
| **2. Remote GKE deployment interface** | gRPC control-plane SDK (`FlyteRemote`) targeting FlyteAdmin: `register_script` / `register_workflow` / `register_launch_plan`, `execute(..., wait=...)`, `fetch_execution`, `wait`, `sync_execution`, `terminate`, `recent_executions`, `launch_backfill`. **No built-in log-streaming method on `FlyteRemote`** (must follow `TaskExecution.closure.logs` links or query Cloud Logging/K8s). Multi-tenancy uses Flyte `project`/`domain` mapped to K8s namespaces + GKE Workload Identity per IAM role. Requires pre-built container images (or fast-register code tarballs onto a base image). | REST/OpenAPI client (`kfp.Client`) wrapping `kfp-server-api`: `upload_pipeline`, `upload_pipeline_version`, `create_run_from_pipeline_package`, `create_recurring_run`, `get_run`, `wait_for_run_completion`, `terminate_run`, `list_runs`, `delete_recurring_run`. No native `stream_logs` on `Client` (falls back to Argo pod logs / Cloud Logging). Multi-tenancy uses KFP Profiles / K8s namespaces + `service_account` param for Workload Identity. Compiled YAML defaults to runtime `pip install` inside `python:3.11-slim` unless custom base images are built and `packages_to_install` removed. | Native Kubernetes CRDs (`Workflow`, `CronWorkflow`, `WorkflowTemplate`) via `kubernetes.client.CustomObjectsApi` (already how GDC talks to GKE!) or Argo Server REST API. Full control-plane lifecycle maps cleanly: submit (`create_namespaced_custom_object`), poll (`get_namespaced_custom_object` / watch), logs (`CoreV1Api.read_namespaced_pod_log` or Argo Server log stream endpoint), schedule (`CronWorkflow` CRD), teardown (`delete_namespaced_custom_object`). Multi-tenancy = standard K8s namespaces + RBAC + `serviceAccountName` with GKE Workload Identity. Expects a standard container image (`python` + `steps.py` + deps). |
| **3. GKE operational footprint & Postgres fit** | **Medium-High.** Control plane requires FlyteAdmin, FlytePropeller, DataCatalog (and optional console/auth). **Supports PostgreSQL natively** (can point at CloudNativePG or Cloud SQL) + **GCS** directly (no MinIO required in production GKE). Local/sandbox Helm charts (`flyte-deps`) bundle Postgres + MinIO. | **High & poor CNPG fit.** Ships API server, UI, **MLMD gRPC server**, Persistence Agent, cache server, and **Argo Workflows controller underneath**. Crucially, **KFP v2's MLMD PostgreSQL backend is officially dev/eval-only** due to concurrency race conditions on metadata type creation — production deployments require **MySQL**, introducing a second database engine alongside CloudNativePG. GCS supported for artifact root. | **Low & best CNPG fit.** Core runtime is a single `workflow-controller` (+ optional `argo-server` for UI/REST/artifact download). **Optional PostgreSQL persistence/archiving (`archive: true`) works directly on CloudNativePG** to offload completed workflows from `etcd`, and **GCS** is configured natively in `workflow-controller-configmap` using GKE Workload Identity (no `serviceAccountKeySecret`, no MinIO). |
| **4. AI-agent authoring ergonomics** | Good Pythonic authoring (`@task`/`@workflow`, standard type hints), **but** introduces Flyte-specific abstractions (`StructuredDataset`, `FlyteFile`, `NamedTuple` multi-outputs, `LaunchPlan`, `flytekit.current_context().working_directory`). Gotcha observed: dynamic loading via `importlib.spec_from_file_location` without `sys.modules` registration crashed `extract_task_module` with `AssertionError`. Heavy client dependency footprint (102 packages, including `adlfs`, `s3fs`, `gcsfs`, `aiobotocore`, `azure-*`, `docker`). | Familiar decorator syntax, **but** sharp authoring edges observed firsthand: (1) adding `from __future__ import annotations` (PEP 563) crashed `@dsl.component` at import time with `TypeError: Artifacts must have both a schema_title and a schema_version, separated by @. Got: Output[Dataset]`; (2) component bodies must be fully self-contained (all imports inside function bodies) because they are serialized as raw strings into YAML; (3) schedule cannot live next to pipeline definition. | Plain Python CLI (`steps.py`) with zero orchestrator imports — easiest code for an AI agent to generate, modify, and unit-test. Downside: verbose, string-interpolated YAML (`workflow.yaml` + `cron_workflow.yaml`) where mismatched artifact names (`from: "{{tasks.load.outputs.artifacts.raw-data}}"`) only fail at validation/submission time unless validated by schema/harness. |
| **5. Local execution & validation** | **Best local runtime fidelity.** `pyflyte run poc/orchestrator-comparison/flyte/workflow.py batch_ml_workflow` executed all 4 tasks locally with zero cluster, exercising `StructuredDataset` Parquet serialization and `FlyteFile` handling. Verified output: `accuracy=0.9333333333333333`. | **Compile-time IR check + optional local runner.** `kfp.compiler.Compiler().compile(...)` validates DAG wiring, types, and emits `compiled_pipeline.yaml` (330 lines) without a cluster. `kfp.local` exposes `SubprocessRunner` and `DockerRunner` (not exercised in this POC) for local component runs. | **Step execution + static YAML checks.** `steps.py` executes all 4 stages locally with plain Python and zero orchestrator deps. Without `argo lint` or a live cluster, manifest validation is limited to YAML parsing + structural checks (e.g., `yaml.safe_load` / CRD OpenAPI schema validation). |
| **6. Scheduling (`0 6 * * *`) & measured LOC** | Native `LaunchPlan.get_or_create(..., schedule=CronSchedule(schedule="0 6 * * *"))` (5-field cron). Activated/deactivated via `FlyteRemote.activate_launchplan` / `deactivate_launchplan`. **182 LOC** (`workflow.py`) + **5 LOC** (`requirements.txt`). | **Not embedded in compiled YAML.** Attached at submission time via `kfp.Client.create_recurring_run(..., cron_expression="0 0 6 * * *")`. **Important quirk verified in SDK docstring:** requires **6-field `robfig/cron`** (leading seconds field), not standard 5-field `"0 6 * * *"`. **180 LOC** (`pipeline.py`) + **330 LOC generated** (`compiled_pipeline.yaml`) + **5 LOC** (`requirements.txt`). | Native `CronWorkflow` CRD with `schedule: "0 6 * * *"` and `timezone: "UTC"` (note: Argo v3.6+ also supports `schedules: [...]` list). **158 LOC** (`steps.py`) + **181 LOC** (`workflow.yaml`) + **184 LOC** (`cron_workflow.yaml`) = **523 total LOC** (reduces to ~340 LOC when sharing a `WorkflowTemplate`). |

---

## Detailed Findings by Priority Area

### 1. Asset Serialization & CloudNativePG / GCS Storage Handoff

#### Flyte
Running `pyflyte run` printed:
```text
WorkflowOutput(predictions=StructuredDataset(uri=None, file_format='parquet'), model=/var/folders/.../model.joblib, accuracy=0.9333333333333333)
```
- **What worked well:** `StructuredDataset` handled DataFrame-to-Parquet serialization transparently via `pyarrow` with zero manual file paths, and `FlyteFile` handled `joblib` binary artifacts cleanly.
- **Storage tradeoff for GDC:** On GKE, Flyte writes every intermediate `StructuredDataset` and `FlyteFile` to GCS and registers metadata in FlyteAdmin's PostgreSQL DB + DataCatalog. For CloudNativePG-backed feature/prediction tables, tasks can still read/write Postgres directly and only pass table identifiers, avoiding double-storing large tables in GCS — while losing `StructuredDataset` lineage on those tables.

#### Kubeflow Pipelines v2
Inspecting the compiled `poc/orchestrator-comparison/kubeflow/compiled_pipeline.yaml` (`schemaVersion: 2.1.0`, `sdkVersion: kfp-2.18.3`) revealed:
- Artifact types are only opaque schema tags: `system.Dataset@0.0.1`, `system.Model@0.0.1`, and `system.Metrics@0.0.1`. Format serialization (`to_parquet`, `joblib.dump`) lives entirely inside user code against `artifact.path`.
- **No storage bucket (`pipeline_root`) is baked into the YAML** — it must be passed at runtime (e.g., `pipeline_root="gs://<bucket>"` in `kfp.Client.create_run_from_pipeline_package`) or set cluster-wide.
- **Every task runs inline ephemeral source with runtime `pip install` by default:**
  ```yaml
  command:
  - sh
  - -c
  - "... pip install --quiet 'pandas>=2.0.0' 'scikit-learn>=1.3.0' 'pyarrow>=14.0.0' 'joblib>=1.3.0' && pip install --quiet 'kfp==2.18.3' '--no-deps' ..."
  ```
  For deterministic, fast, air-gapped GKE runs, GDC would need to build custom images and omit `packages_to_install` (making the component image build workflow identical to Argo's).
- `cachingOptions: { enableCache: true }` is enabled on all 4 tasks by default.
- MLMD is mandatory in KFP v2 and creates a parallel lineage/metadata store alongside CloudNativePG.

#### Argo Workflows
In `poc/orchestrator-comparison/argo/workflow.yaml`:
- Every artifact sets `archive: { none: {} }` so Argo uploads raw `.parquet` / `.joblib` / `.json` files directly to `gs://<bucket>/runs/{{workflow.name}}/...` without tarring them (important if downstream serving pods or GDC tools read those GCS objects directly).
- The `accuracy` scalar is exported via `outputs.parameters` from `/tmp/work/accuracy.txt`, demonstrating lightweight parameter passing alongside blob artifacts.
- **Cleanest CNPG split:** `steps.py` can read/write structured tables directly in CloudNativePG (via `cnpg-app-credentials` Secret injected in `load-data`) and reserve GCS strictly for model/scaler binaries — zero redundant metadata store required.

---

### 2. Remote GKE Deployment Interface for GDC

Verified SDK signatures from the installed packages:

- **Flyte (`flytekit.remote.FlyteRemote`, `flytekit==1.16.32`):**
  - Package/register: `register_script(entity, image_config, version, project, domain, ...)`, `register_workflow(...)`, `register_launch_plan(...)`, `fast_package`, `fast_register_workflow`
  - Trigger/track: `execute(entity, inputs, project, domain, ..., wait=False)`, `fetch_execution(project, domain, name)`, `wait(execution, timeout, poll_interval, sync_nodes=True)`, `sync_execution(...)`, `recent_executions`, `launch_backfill`
  - Schedule: `activate_launchplan`, `deactivate_launchplan`, `fetch_active_launchplan`
  - Teardown: `terminate(execution, cause)`
  - Logs: No direct log-streaming method on `FlyteRemote` (uses task log links via `closure.logs` or external Cloud Logging/K8s API).
  - Control-plane transport: gRPC to FlyteAdmin (requires ingress/TLS/auth setup between GDC control plane and GKE).

- **Kubeflow Pipelines (`kfp.Client`, `kfp==2.18.3`):**
  - Package/register: `upload_pipeline(pipeline_package_path, pipeline_name, description, namespace)`, `upload_pipeline_version(...)`
  - Trigger/track: `create_run_from_pipeline_package(pipeline_file, arguments, run_name, experiment_name, namespace, pipeline_root, enable_caching, service_account, ...)`, `get_run(run_id)`, `wait_for_run_completion(run_id, timeout, sleep_duration=5)`, `list_runs(...)`
  - Schedule: `create_recurring_run(..., cron_expression="0 0 6 * * *", namespace=..., service_account=...)`, `delete_recurring_run(recurring_run_id)`
  - Teardown: `terminate_run(run_id)`
  - Logs: No log-streaming method on `kfp.Client` (must query underlying Argo pod logs / Cloud Logging).
  - Control-plane transport: HTTP/REST to KFP API server.

- **Argo Workflows (Kubernetes CRDs / Argo Server REST):**
  - Package/register: Deploy container image to Artifact Registry; optionally apply a `WorkflowTemplate` CRD (`argoproj.io/v1alpha1`).
  - Trigger/track: `CustomObjectsApi.create_namespaced_custom_object` / `get_namespaced_custom_object` / `list_namespaced_custom_object` (with standard K8s watch support) against `group="argoproj.io", version="v1alpha1", plural="workflows"`.
  - Schedule: Apply/patch `CronWorkflow` CRD (`plural="cronworkflows"`).
  - Teardown: `delete_namespaced_custom_object` (or `argo-server` `PUT /api/v1/workflows/{ns}/{name}/terminate`).
  - Logs: Standard `CoreV1Api.read_namespaced_pod_log(..., follow=True)` or Argo Server SSE log stream endpoint — works out of the box with GDC's Kubernetes API access.
  - Auth/multi-tenancy: Pure Kubernetes RBAC + namespaces + GKE Workload Identity (`iam.gke.io/gcp-service-account` annotation on `gdc-batch-runner`), zero extra auth layer between GDC and a second control plane.

---

### 3. Measured Line Counts & Dependency Footprint

| File | Total Lines (`wc -l`) | Role |
|---|---|---|
| `reference/pipeline.py` | 146 | Plain-Python baseline (no orchestrator) |
| `flyte/workflow.py` | 182 | Tasks, workflow, `LaunchPlan` (`0 6 * * *`) |
| `flyte/requirements.txt` | 5 | Installs 102 total packages (`flytekit==1.16.32`) |
| `kubeflow/pipeline.py` | 180 | Components, pipeline, compiler entrypoint |
| `kubeflow/compiled_pipeline.yaml` | 330 | Generated KFP IR v2.1.0 YAML (no schedule) |
| `kubeflow/requirements.txt` | 5 | Installs 46 total packages (`kfp==2.18.3`) |
| `argo/steps.py` | 158 | Standalone 4-subcommand CLI (no orchestrator) |
| `argo/workflow.yaml` | 181 | Standalone `Workflow` CRD manifest |
| `argo/cron_workflow.yaml` | 184 | Standalone `CronWorkflow` CRD (`0 6 * * *` UTC) |

---

### 4. Notable Hands-On Gotchas Observed

1. **KFP v2 breaks on `from __future__ import annotations`:** `kfp==2.18.3` raised `TypeError: Artifacts must have both a schema_title and a schema_version, separated by @. Got: Output[Dataset]` until `from __future__ import annotations` was removed from `kubeflow/pipeline.py`. AI agents routinely emit PEP 563 future imports, so any KFP harness would need explicit lint/prompt guardrails.
2. **KFP v2 cron format mismatch:** `kfp.Client.create_recurring_run` uses 6-field `robfig/cron` (with seconds, `"0 0 6 * * *"`), not standard 5-field cron (`"0 6 * * *"`). Schedules are also decoupled from `compiled_pipeline.yaml`.
3. **Flyte dynamic module loading:** Loading `flyte/workflow.py` via `importlib.util.spec_from_file_location` without registering in `sys.modules` fails in `flytekit.core.tracker.extract_task_module` (`AssertionError: Unable to determine module`). Normal imports and `pyflyte run` work cleanly.
4. **Flyte client dependency bloat:** `flytekit==1.16.32` pulled **102 packages** (including AWS/Azure/Docker/gRPC/keyring stacks) even when only targeting local + GCS.
5. **Argo YAML duplication:** Without a shared `WorkflowTemplate`, `workflow.yaml` and `cron_workflow.yaml` duplicate the DAG and template definitions (~180 lines each). Production GDC should always generate or reference a single `WorkflowTemplate`.

---

## Recommendation (Input to Follow-On GDC Batch Architecture Ticket)

1. **Start with Argo Workflows as the primary GDC v1 execution engine on GKE + CloudNativePG:**
   - Smallest operational surface (`workflow-controller` + optional `argo-server`), **native PostgreSQL archiving directly on CloudNativePG**, native GCS + GKE Workload Identity without MinIO, and direct Kubernetes CRD lifecycle control (`CustomObjectsApi` + `read_namespaced_pod_log`) that matches how GDC already manages GKE workloads.
   - Keeps user/AI-agent ML code completely decoupled from any orchestrator SDK (`steps.py` is plain Python), matching Geronimo's move away from a bespoke DSL toward a lightweight agent harness.
   - Mitigation for YAML boilerplate: have GDC's control plane generate a single `WorkflowTemplate` + `CronWorkflow` pair (or thin typed spec → manifest renderer) rather than asking agents to hand-maintain duplicate YAML manifests, and run `argo lint` / OpenAPI CRD validation in CI/harness checks.
2. **Keep Flyte as the future upgrade option** if GDC later needs built-in typed DataFrame caching, memoization, DAG backfills (`launch_backfill`), or pure-Python workflow authoring across large ML teams. Flyte fits CloudNativePG and GCS cleanly, so moving to it later wouldn't force a second database engine — it mainly trades higher control-plane complexity and SDK coupling for richer ML workflow semantics.
3. **De-prioritize Kubeflow Pipelines (`kfp` v2) for GDC on GKE + CloudNativePG** unless KFP v3 removes the MySQL requirement for MLMD. Running MySQL in production solely for KFP/MLMD alongside CloudNativePG — while also running Argo Workflows underneath KFP — adds operational cost without giving GDC stronger serialization, scheduling, or agent authoring ergonomics than Argo directly or Flyte.

### Key Open Questions for the Follow-On Architecture Ticket
- Will GDC's control plane run inside the target GKE cluster (in-cluster `CustomObjectsApi`) or remotely (kubeconfig/GKE API auth)?
- Should Argo's `workflow-controller` persist archived workflows into the same CloudNativePG cluster as user data (separate database/role) or a dedicated small CNPG cluster?
- What standardized container image build & Artifact Registry flow will package agent-generated Python scripts for Argo `WorkflowTemplate` steps?
