"""Tests for database configuration schema and GDC serialization."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from geronimo.config.loader import ConfigurationError, load_config
from geronimo.config.schema import (
    AnalyticalAccessMode,
    AnalyticalDatabaseConfig,
    DatabaseConfig,
    DatabaseHibernationConfig,
    DatabasePoolingConfig,
    DatabaseProfile,
    DatabaseProvider,
    DatabaseStorageClass,
    GeronimoConfig,
    PostgresExtension,
    TransactionalDatabaseConfig,
)
from geronimo.gdc.client import GeronimoCloudClient
from geronimo.gdc.target import GeronimoCloudTarget


class TestDatabaseSchemaDefaults:
    """Tests for default values and enum definitions."""

    def test_enum_values(self):
        assert [e.value for e in PostgresExtension] == [
            "postgis",
            "pgvector",
            "pg_trgm",
            "btree_gist",
        ]
        assert [e.value for e in DatabaseProvider] == [
            "cnpg",
            "cloudsql-shared",
            "cloudsql-dedicated",
        ]
        assert [e.value for e in DatabaseProfile] == [
            "micro",
            "standard",
            "high-cpu",
            "prod-ha",
        ]
        assert [e.value for e in DatabaseStorageClass] == [
            "standard-rwo",
            "premium-rwo",
        ]
        assert [e.value for e in AnalyticalAccessMode] == ["ro", "rw"]

    def test_transactional_defaults_vanilla_postgres(self):
        cfg = TransactionalDatabaseConfig()
        assert cfg.enabled is False
        assert cfg.provider == DatabaseProvider.CNPG
        assert cfg.profile == DatabaseProfile.STANDARD
        assert cfg.storage_size == "10Gi"
        assert cfg.storage_class == DatabaseStorageClass.STANDARD_RWO
        assert cfg.extensions == []
        assert cfg.query_timeout_ms == 5000
        assert cfg.read_only_queries is True
        assert cfg.pooling == DatabasePoolingConfig()
        assert cfg.hibernation == DatabaseHibernationConfig()

    def test_pooling_defaults(self):
        cfg = DatabasePoolingConfig()
        assert cfg.enabled is True
        assert cfg.pool_mode == "transaction"
        assert cfg.max_client_conn == 1000
        assert cfg.default_pool_size == 20

    def test_hibernation_defaults(self):
        cfg = DatabaseHibernationConfig()
        assert cfg.enabled is False
        assert cfg.idle_minutes == 30

    def test_analytical_defaults(self):
        cfg = AnalyticalDatabaseConfig()
        assert cfg.enabled is False
        assert cfg.access == AnalyticalAccessMode.RW

    def test_database_config_defaults(self):
        cfg = DatabaseConfig()
        assert cfg.transactional == TransactionalDatabaseConfig()
        assert cfg.analytical == AnalyticalDatabaseConfig()

    def test_geronimo_config_database_defaults_to_none(self):
        cfg = GeronimoConfig(project={"name": "test"})
        assert cfg.database is None


class TestDatabaseSchemaValidation:
    """Tests for allowlists, constraints, and extra='forbid'."""

    def test_accepts_opt_in_extensions(self):
        cfg = TransactionalDatabaseConfig(
            enabled=True,
            extensions=["postgis", "pgvector", "pg_trgm", "btree_gist"],
        )
        assert cfg.extensions == [
            PostgresExtension.POSTGIS,
            PostgresExtension.PGVECTOR,
            PostgresExtension.PG_TRGM,
            PostgresExtension.BTREE_GIST,
        ]

    def test_rejects_unknown_extension(self):
        with pytest.raises(ValidationError):
            TransactionalDatabaseConfig(extensions=["postgis", "timescaledb"])

    @pytest.mark.parametrize("size", ["0Gi", "10GB", "10", "-5Gi", "abc", "05Gi"])
    def test_rejects_invalid_storage_size(self, size: str):
        with pytest.raises(ValidationError):
            TransactionalDatabaseConfig(storage_size=size)

    @pytest.mark.parametrize("size", ["1Gi", "10Gi", "512Mi", "100Gi"])
    def test_accepts_valid_storage_size(self, size: str):
        cfg = TransactionalDatabaseConfig(storage_size=size)
        assert cfg.storage_size == size

    @pytest.mark.parametrize("timeout", [99, 300001])
    def test_rejects_query_timeout_out_of_bounds(self, timeout: int):
        with pytest.raises(ValidationError):
            TransactionalDatabaseConfig(query_timeout_ms=timeout)

    def test_rejects_invalid_pooling_and_hibernation_values(self):
        with pytest.raises(ValidationError):
            DatabasePoolingConfig(pool_mode="statement")
        with pytest.raises(ValidationError):
            DatabasePoolingConfig(max_client_conn=9)
        with pytest.raises(ValidationError):
            DatabasePoolingConfig(default_pool_size=0)
        with pytest.raises(ValidationError):
            DatabaseHibernationConfig(idle_minutes=4)

    @pytest.mark.parametrize(
        "model_cls",
        [
            DatabasePoolingConfig,
            DatabaseHibernationConfig,
            TransactionalDatabaseConfig,
            AnalyticalDatabaseConfig,
            DatabaseConfig,
        ],
    )
    def test_extra_fields_forbidden(self, model_cls):
        with pytest.raises(ValidationError):
            model_cls(unknown_field="nope")


class TestLoadConfigDatabase:
    """Tests for load_config with and without database sections."""

    def test_load_config_without_database(self, tmp_path: Path):
        config_path = tmp_path / "geronimo.yaml"
        config_path.write_text(
            """
project:
  name: legacy-project
  version: "1.0.0"
model:
  type: realtime
  framework: sklearn
"""
        )
        cfg = load_config(config_path)
        assert cfg.database is None

    def test_load_config_with_database_defaults(self, tmp_path: Path):
        config_path = tmp_path / "geronimo.yaml"
        config_path.write_text(
            """
project:
  name: db-project
  version: "1.2.0"
database:
  transactional:
    enabled: true
"""
        )
        cfg = load_config(config_path)
        assert cfg.database is not None
        assert cfg.database.transactional.enabled is True
        assert cfg.database.transactional.extensions == []
        assert cfg.database.analytical.enabled is False

    def test_load_config_with_full_database_section(self, tmp_path: Path):
        config_path = tmp_path / "geronimo.yaml"
        config_path.write_text(
            """
project:
  name: db-project
  version: "2.0.0"
database:
  transactional:
    enabled: true
    provider: cloudsql-dedicated
    profile: prod-ha
    storage_size: 50Gi
    storage_class: premium-rwo
    extensions:
      - postgis
      - pgvector
    pooling:
      enabled: true
      pool_mode: session
      max_client_conn: 500
      default_pool_size: 25
    hibernation:
      enabled: true
      idle_minutes: 15
    query_timeout_ms: 10000
    read_only_queries: false
  analytical:
    enabled: true
    access: ro
"""
        )
        cfg = load_config(config_path)
        assert cfg.database is not None
        tx = cfg.database.transactional
        assert tx.provider == DatabaseProvider.CLOUDSQL_DEDICATED
        assert tx.profile == DatabaseProfile.PROD_HA
        assert tx.storage_size == "50Gi"
        assert tx.storage_class == DatabaseStorageClass.PREMIUM_RWO
        assert tx.extensions == [PostgresExtension.POSTGIS, PostgresExtension.PGVECTOR]
        assert tx.pooling.pool_mode == "session"
        assert tx.pooling.max_client_conn == 500
        assert tx.pooling.default_pool_size == 25
        assert tx.hibernation.enabled is True
        assert tx.hibernation.idle_minutes == 15
        assert tx.query_timeout_ms == 10000
        assert tx.read_only_queries is False
        assert cfg.database.analytical.enabled is True
        assert cfg.database.analytical.access == AnalyticalAccessMode.RO

    def test_load_config_rejects_unknown_extension(self, tmp_path: Path):
        config_path = tmp_path / "geronimo.yaml"
        config_path.write_text(
            """
project:
  name: bad-ext
database:
  transactional:
    enabled: true
    extensions:
      - not_a_real_ext
"""
        )
        with pytest.raises(ConfigurationError):
            load_config(config_path)

    def test_load_config_rejects_unknown_database_field(self, tmp_path: Path):
        config_path = tmp_path / "geronimo.yaml"
        config_path.write_text(
            """
project:
  name: bad-field
database:
  transactional:
    enabled: true
    unexpected_key: 123
"""
        )
        with pytest.raises(ConfigurationError):
            load_config(config_path)


class TestGdcDatabaseSerialization:
    """Tests for GDC target payload serialization and teardown purge_db flag."""

    @staticmethod
    def _make_target(project: str) -> GeronimoCloudTarget:
        with patch("geronimo.gdc.target.GeronimoCloudClient"):
            return GeronimoCloudTarget(project=project)

    def test_payload_omits_database_when_none(self, tmp_path: Path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "geronimo.yaml").write_text(
            """
project:
  name: no-db
  version: "1.0.0"
"""
        )
        target = self._make_target("no-db")
        payload = target._deployment_config_payload()
        assert "database" not in payload

    def test_payload_serializes_database_when_present(self, tmp_path: Path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "geronimo.yaml").write_text(
            """
project:
  name: with-db
  version: "1.5.0"
database:
  transactional:
    enabled: true
    provider: cnpg
    profile: high-cpu
    extensions:
      - pgvector
  analytical:
    enabled: true
    access: ro
"""
        )
        target = self._make_target("with-db")
        payload = target._deployment_config_payload()
        assert "database" in payload
        assert payload["database"] == {
            "transactional": {
                "enabled": True,
                "provider": "cnpg",
                "profile": "high-cpu",
                "storage_size": "10Gi",
                "storage_class": "standard-rwo",
                "extensions": ["pgvector"],
                "pooling": {
                    "enabled": True,
                    "pool_mode": "transaction",
                    "max_client_conn": 1000,
                    "default_pool_size": 20,
                },
                "hibernation": {
                    "enabled": False,
                    "idle_minutes": 30,
                },
                "query_timeout_ms": 5000,
                "read_only_queries": True,
            },
            "analytical": {
                "enabled": True,
                "access": "ro",
            },
        }

    @patch("geronimo.gdc.client.api_client")
    def test_teardown_omits_purge_db_by_default(self, mock_api_client):
        mock_http = mock_api_client.return_value.__enter__.return_value
        mock_resp = MagicMock()
        mock_resp.status_code = 204
        mock_http.delete.return_value = mock_resp

        client = GeronimoCloudClient(token="tok")
        assert client.teardown("dep-1") == {}
        mock_http.delete.assert_called_once_with("/deployments/dep-1")

    @patch("geronimo.gdc.client.api_client")
    def test_teardown_passes_purge_db_when_true(self, mock_api_client):
        mock_http = mock_api_client.return_value.__enter__.return_value
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": "dep-1", "status": "terminated"}
        mock_http.delete.return_value = mock_resp

        client = GeronimoCloudClient(token="tok")
        result = client.teardown("dep-1", purge_db=True)
        assert result == {"id": "dep-1", "status": "terminated"}
        mock_http.delete.assert_called_once_with(
            "/deployments/dep-1",
            params={"purge_db": "true"},
        )

    def test_destroy_omits_purge_db_by_default(self):
        target = self._make_target("my-proj")
        target.client.get_active_deployment.return_value = "dep-1"
        target.client.teardown.return_value = {}

        target.destroy()
        target.client.teardown.assert_called_once_with("dep-1")

    def test_destroy_passes_purge_db_when_true(self):
        target = self._make_target("my-proj")
        target.client.get_active_deployment.return_value = "dep-1"
        target.client.teardown.return_value = {}

        target.destroy(purge_db=True)
        target.client.teardown.assert_called_once_with("dep-1", purge_db=True)
