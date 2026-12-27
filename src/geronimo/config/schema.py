"""Configuration schema definitions for Geronimo.

This module defines Pydantic models for the geronimo.yaml configuration file.
"""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ModelType(str, Enum):
    """Type of ML model deployment."""

    REALTIME = "realtime"
    BATCH = "batch"


class MLFramework(str, Enum):
    """Supported ML frameworks."""

    SKLEARN = "sklearn"
    PYTORCH = "pytorch"
    TENSORFLOW = "tensorflow"
    XGBOOST = "xgboost"
    CUSTOM = "custom"


class AlertType(str, Enum):
    """Types of alert destinations."""

    SLACK = "slack"
    EMAIL = "email"


class PostgresExtension(str, Enum):
    """Supported opt-in PostgreSQL extensions."""

    POSTGIS = "postgis"
    PGVECTOR = "pgvector"
    PG_TRGM = "pg_trgm"
    BTREE_GIST = "btree_gist"


class DatabaseProvider(str, Enum):
    """Supported PostgreSQL database providers."""

    CNPG = "cnpg"
    CLOUDSQL_SHARED = "cloudsql-shared"
    CLOUDSQL_DEDICATED = "cloudsql-dedicated"


class DatabaseProfile(str, Enum):
    """Database sizing profile."""

    MICRO = "micro"
    STANDARD = "standard"
    HIGH_CPU = "high-cpu"
    PROD_HA = "prod-ha"


class DatabaseStorageClass(str, Enum):
    """Kubernetes storage class for transactional database volumes."""

    STANDARD_RWO = "standard-rwo"
    PREMIUM_RWO = "premium-rwo"


class AnalyticalAccessMode(str, Enum):
    """Access mode for the company-level analytical database."""

    RO = "ro"
    RW = "rw"


# ============================================================================
# Sub-configurations
# ============================================================================


class ProjectConfig(BaseModel):
    """Project metadata configuration."""

    name: str = Field(..., description="Project name (lowercase, hyphens allowed)")
    version: str = Field(default="1.0.0", description="Semantic version")
    description: Optional[str] = Field(
        default=None, description="Brief project description"
    )


class ModelConfig(BaseModel):
    """ML model configuration."""

    type: ModelType = Field(
        default=ModelType.REALTIME, description="Deployment type (realtime or batch)"
    )
    framework: MLFramework = Field(
        default=MLFramework.SKLEARN, description="ML framework used"
    )
    artifact_path: Optional[str] = Field(
        default="models/model.joblib", description="Path to model artifact"
    )
    mcp_enabled: bool = Field(
        default=True,
        description="Enable MCP server for AI agent integration (realtime only)",
    )


class RuntimeConfig(BaseModel):
    """Python runtime configuration."""

    python_version: str = Field(default="3.11", description="Python version")
    dependencies: list[str] = Field(
        default_factory=list, description="Additional pip dependencies"
    )


class ScalingConfig(BaseModel):
    """Auto-scaling configuration."""

    min_instances: int = Field(
        default=1, ge=0, description="Minimum number of instances"
    )
    max_instances: int = Field(
        default=4, ge=1, description="Maximum number of instances"
    )
    target_cpu_percent: int = Field(
        default=70, ge=1, le=100, description="Target CPU utilization for scaling"
    )


class InfrastructureConfig(BaseModel):
    """Infrastructure resource configuration."""

    model_config = ConfigDict(extra="forbid")

    cpu: int = Field(
        default=512,
        description="CPU units",
    )
    memory: int = Field(
        default=1024,
        description="Memory in MB",
    )
    scaling: ScalingConfig = Field(default_factory=ScalingConfig)
    gpu: Optional[str] = Field(
        default=None, description="Requested GPU type, e.g. nvidia-tesla-t4"
    )


class AlertConditions(BaseModel):
    """Conditions that trigger alerts."""

    error_rate_threshold: float = Field(
        default=0.01, ge=0, le=1, description="Error rate threshold (0-1)"
    )
    latency_p99_threshold_ms: int = Field(
        default=500, ge=1, description="P99 latency threshold in milliseconds"
    )
    data_drift_threshold: float = Field(
        default=0.1, ge=0, le=1, description="Data drift detection threshold"
    )


class AlertConfig(BaseModel):
    """Alert destination configuration."""

    type: AlertType = Field(..., description="Alert destination type")
    channel: Optional[str] = Field(
        default=None, description="Slack channel or email address"
    )
    webhook_url: Optional[str] = Field(
        default=None, description="Webhook URL for Slack"
    )
    conditions: AlertConditions = Field(default_factory=AlertConditions)


class SourceSystem(str, Enum):
    """Database source systems for query-based data capture."""

    SNOWFLAKE = "snowflake"
    POSTGRES = "postgres"
    SQLSERVER = "sqlserver"


class DriftDetectionConfig(BaseModel):
    """Drift detection configuration."""

    enabled: bool = Field(default=False, description="Enable drift detection")
    storage_bucket: str = Field(
        default="model-monitoring",
        description="Object storage bucket for storing snapshots and reports",
        alias="s3_bucket",  # keep backwards compatibility if loaded from older config
    )
    sampling_rate: float = Field(
        default=0.05,
        ge=0.001,
        le=1.0,
        description="Fraction of requests to sample (0.001-1.0)",
    )
    window_days: int = Field(
        default=7,
        ge=1,
        le=90,
        description="Rolling window size in days for recent data",
    )
    drift_threshold: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Threshold for feature drift detection",
    )
    dataset_drift_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Fraction of drifted features to trigger dataset drift",
    )
    retention_days: int = Field(
        default=90,
        ge=1,
        description="Days to retain historical snapshots",
    )
    auto_capture_on_deploy: bool = Field(
        default=True,
        description="Automatically capture reference on deployment",
    )


class MonitoringConfig(BaseModel):
    """Monitoring and observability configuration."""

    model_config = ConfigDict(extra="forbid")

    metrics: list[str] = Field(
        default_factory=lambda: [
            "latency_p50",
            "latency_p99",
            "error_rate",
            "request_count",
            "prediction_distribution",
        ],
        description="Metrics to collect",
    )
    alerts: list[AlertConfig] = Field(
        default_factory=list, description="Alert configurations"
    )
    drift_detection: DriftDetectionConfig = Field(
        default_factory=DriftDetectionConfig, description="Drift detection settings"
    )


class EnvironmentConfig(BaseModel):
    """Deployment environment configuration."""

    name: str = Field(..., description="Environment name (dev, staging, prod)")
    auto_deploy: bool = Field(
        default=False, description="Auto-deploy on pipeline success"
    )
    approval_required: bool = Field(
        default=False, description="Require manual approval for deployment"
    )
    variables: dict[str, str] = Field(
        default_factory=dict, description="Environment-specific variables"
    )


class DeploymentConfig(BaseModel):
    """Deployment pipeline configuration."""

    model_config = ConfigDict(extra="forbid")

    environments: list[EnvironmentConfig] = Field(
        default_factory=lambda: [
            EnvironmentConfig(name="dev", auto_deploy=True),
            EnvironmentConfig(name="prod", approval_required=True),
        ],
        description="Deployment environments",
    )


class BatchJobConfig(BaseModel):
    """Individual batch job configuration."""

    name: str = Field(..., description="Job name")
    flow_file: str = Field(..., description="Path to Metaflow flow file")
    schedule: Optional[str] = Field(
        default=None, description="Cron schedule expression"
    )
    cpu: int = Field(default=4, description="CPU cores for batch compute")
    memory: int = Field(default=8192, description="Memory in MB")


class BatchConfig(BaseModel):
    """Batch job configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Enable batch job generation")
    jobs: list[BatchJobConfig] = Field(
        default_factory=list, description="Batch job definitions"
    )


class DatabasePoolingConfig(BaseModel):
    """Connection pooling configuration for transactional PostgreSQL."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True, description="Enable connection pooling")
    pool_mode: Literal["transaction", "session"] = Field(
        default="transaction", description="PgBouncer pool mode"
    )
    max_client_conn: int = Field(
        default=1000, ge=10, description="Maximum client connections"
    )
    default_pool_size: int = Field(
        default=20, ge=1, description="Default server pool size"
    )


class DatabaseHibernationConfig(BaseModel):
    """Hibernation configuration for idle transactional databases."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Enable scale-to-zero hibernation")
    idle_minutes: int = Field(
        default=30, ge=5, description="Idle duration in minutes before hibernating"
    )


class TransactionalDatabaseConfig(BaseModel):
    """Per-project transactional PostgreSQL configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False, description="Enable per-project transactional database"
    )
    provider: DatabaseProvider = Field(
        default=DatabaseProvider.CNPG, description="Database provider backend"
    )
    profile: DatabaseProfile = Field(
        default=DatabaseProfile.STANDARD, description="Compute/memory sizing profile"
    )
    storage_size: str = Field(
        default="10Gi",
        pattern=r"^[1-9][0-9]*(Gi|Mi)$",
        description="Persistent volume size (e.g. 10Gi, 512Mi)",
    )
    storage_class: DatabaseStorageClass = Field(
        default=DatabaseStorageClass.STANDARD_RWO,
        description="Kubernetes storage class",
    )
    extensions: list[PostgresExtension] = Field(
        default_factory=list,
        description="Opt-in PostgreSQL extensions (defaults to vanilla PostgreSQL 18)",
    )
    pooling: DatabasePoolingConfig = Field(default_factory=DatabasePoolingConfig)
    hibernation: DatabaseHibernationConfig = Field(
        default_factory=DatabaseHibernationConfig
    )
    query_timeout_ms: int = Field(
        default=5000,
        ge=100,
        le=300000,
        description="Statement timeout in milliseconds",
    )
    read_only_queries: bool = Field(
        default=True, description="Restrict ad-hoc/MCP queries to read-only"
    )


class AnalyticalDatabaseConfig(BaseModel):
    """Company-level mono analytical PostgreSQL configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False, description="Enable access to the mono analytical database"
    )
    access: AnalyticalAccessMode = Field(
        default=AnalyticalAccessMode.RW,
        description="Access mode for the analytical database",
    )


class DatabaseConfig(BaseModel):
    """Database configuration for transactional and analytical PostgreSQL."""

    model_config = ConfigDict(extra="forbid")

    transactional: TransactionalDatabaseConfig = Field(
        default_factory=TransactionalDatabaseConfig
    )
    analytical: AnalyticalDatabaseConfig = Field(
        default_factory=AnalyticalDatabaseConfig
    )


# ============================================================================
# Main Configuration
# ============================================================================


class GeronimoConfig(BaseModel):
    """Root configuration for a Geronimo project.

    This is the Pydantic model for geronimo.yaml files.
    """

    model_config = ConfigDict(extra="forbid")

    project: ProjectConfig = Field(..., description="Project metadata")
    model: ModelConfig = Field(default_factory=ModelConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    infrastructure: InfrastructureConfig = Field(
        default_factory=InfrastructureConfig
    )
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)
    batch: Optional[BatchConfig] = Field(default=None)
    database: Optional[DatabaseConfig] = Field(default=None)

