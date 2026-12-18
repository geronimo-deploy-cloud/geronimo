# Geronimo: The Declarative ML Framework For AI

Build, train, and deploy ML models with production-ready infrastructure and Generative AI MCP support from the start.

Geronimo is like **dbt for AI**:

## Why Geronimo?

### 🚀 Ship Models Faster

Stop writing boilerplate. One command creates a runnable project with FastAPI endpoints, remote MCP support, and lightweight request metrics ready to deploy to Kubernetes on Geronimo Deploy Cloud.

```bash
geronimo init --name iris-realtime --framework sklearn --template realtime

Initializing project: iris-realtime
  Template: realtime
╭───────────────────────────────────────────────────────────────╮
│ ✓ Project 'iris-realtime' created successfully!               │
│                                                               │
│ Template: realtime                                            │
│                                                               │
│ Next steps:                                                   │
│   1. cd iris-realtime                                         │
│   2. uv sync                                                  │
│   3. uvicorn iris_realtime.app:app --reload  # Run API server │
╰───────────────────────────────────────────────────────────────╯
```

### 🧩 Simpler Development

Define your model's **what**, not the **how**. The SDK has 3 core components—each maps to one file:

| Component | File | Purpose |
|-----------|------|---------|
| **DataSource** | `data_sources.py` | Where your data comes from |
| **FeatureSet** | `features.py` | How to transform raw data |
| **Model** | `model.py` | Training and prediction logic |

Then, depending on the template you choose, you'll also have:
| Component | File | Purpose |
|-----------|------|---------|
| **Endpoint** | `endpoint.py` | Request/response handling (realtime) |
| **Pipeline** | `pipeline.py` | Batch job orchestration (batch) |


#### Common Components:

##### data_sources.py — Declare your data
```
training_data = DataSource(name="training", source="snowflake", query=Query.from_file("train.sql"))
```

##### features.py — Define transformations
```
class IrisFeatures(FeatureSet):
    sepal_length = Feature(dtype="numeric", transformer=StandardScaler())
    sepal_width = Feature(dtype="numeric", transformer=StandardScaler())
    petal_length = Feature(dtype="numeric", transformer=StandardScaler())
    petal_width = Feature(dtype="numeric", transformer=StandardScaler())
```

##### model.py — Train and predict
```
class IrisModel(Model):
    name = "iris-realtime"
    features = IrisFeatures()
    
    def train(self, X, y, params): ...
    def predict(self, X): ...
```

#### Deployment Specific:

##### pipeline.py — Run batch jobs
```
class ScoringPipeline(BatchPipeline):
    schedule = Schedule.daily(hour=6)
    def run(self): ...
```

##### endpoint.py — Handle realtime requests
```
class IrisRealtimeEndpoint(Endpoint):
    def preprocess(self, request): ...
    def postprocess(self, prediction): ...
```

##### 🤖 GenAI Agent-Ready

Every realtime project is automatically exposed as an [MCP server](https://modelcontextprotocol.io)—both remotely over Streamable HTTP at `/mcp` when deployed to Geronimo Deploy Cloud, and locally over stdio for desktop agents like Claude Desktop.

```json
{
  "mcpServers": {
    "iris-realtime": {
      "command": "uv",
      "args": ["run", "python", "-m", "iris_realtime.agent"]
    }
  }
}
```

> "Analyze this transaction for fraud risk"  
> → Claude calls your model → Returns risk score

---

## Getting Started

### Installation Options

```bash
pip install geronimo                  # Core
pip install geronimo[mlflow]          # + MLflow
pip install geronimo[databases]       # + Snowflake, Postgres Connectors
pip install geronimo[all]             # Everything
```

### 1. Install and Configure

```bash
pip install geronimo

# First-time setup: configure artifact storage
geronimo config init
```

The setup wizard lets you choose where to store trained models:
- **local** — `~/.geronimo/artifacts` (default)
- **gdc** — Geronimo Deploy Cloud (requires `geronimo auth login`)

MLflow is also supported via `ArtifactStore(backend="mlflow")` when installed with `pip install geronimo[mlflow]`.

### 2. Create a Project

```bash
geronimo init --name my-model --template realtime
```

Choose your template:

| Template | Use Case | Output |
|----------|----------|--------|
| `realtime` | REST APIs, low-latency, remote MCP | FastAPI + `/mcp` + `gdc_` API-key auth + `/metrics` |
| `batch` | Scheduled jobs, bulk scoring | Metaflow + `OutputSpec` |

#### What You Get

A complete, runnable project structure (realtime shown):

```
my-model/
├── src/my_model/
│   ├── sdk/                    # Define your model here
│   │   ├── model.py            # train() + predict()
│   │   ├── features.py         # Feature transformations
│   │   ├── endpoint.py         # Request/response handling
│   │   └── data_sources.py     # Data source definitions
│   ├── app.py                  # FastAPI + /mcp + /metrics (auto-generated)
│   ├── agent.py                # MCP server (auto-generated)
│   └── train.py                # Training script
├── geronimo.yaml               # Deployment config
└── models/                     # Saved artifacts
```

**Focus on the `sdk/` folder.** Everything else is generated for you.

## Integrations

| Integration | Purpose |
|-------------|---------|
| **Geronimo Deploy Cloud (GDC)** | Managed Kubernetes hosting, artifact storage, auth keys, and live monitoring |
| **MLflow** | Optional artifact store backend (`geronimo[mlflow]`) |
| **Snowflake / Postgres / SQL Server** | Optional database connectors (`geronimo[databases]`) |
| **MCP** | AI agent tool exposure (stdio & remote Streamable HTTP at `/mcp`) |

## Deploy to Production

Geronimo deploys models to managed Kubernetes hosted by **Geronimo Deploy Cloud (GDC)**, with built-in HTTP (`/predict`), remote Streamable HTTP MCP (`/mcp`), `gdc_` API-key auth, and live `/metrics`.

```bash
# Authenticate with Geronimo Deploy Cloud
geronimo auth login

# Deploy your model (builds container, provisions K8s + routing, waits until running)
geronimo deploy up --project my-model

# Check status and logs
geronimo deploy status --deployment-id <id>
geronimo deploy logs --deployment-id <id>

# Tear down when finished
geronimo deploy destroy --project my-model
```

To generate a serving `Dockerfile` for inspection or custom builds:

```bash
geronimo generate dockerfile
```

## Documentation

- [Getting Started: Realtime](docs/tutorials/getting_started_realtime.md)
- [Getting Started: Batch](docs/tutorials/getting_started_batch.md)
- [Monitoring & Drift Detection](docs/tutorials/monitoring.md)
- [MCP Integration](docs/tutorials/mcp_integration.md)
- [SDK Reference](docs/tutorials/sdk_reference.md)

---

**Apache 2.0 License** • [GitHub](https://github.com/geronimo-deploy-cloud/geronimo)
