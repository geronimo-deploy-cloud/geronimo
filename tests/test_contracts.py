"""Tests for geronimo.contracts v2 manifest schema, loader, and JSON Schema export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from geronimo.contracts import (
    BatchManifest,
    HttpManifest,
    ManifestValidationError,
    McpManifest,
    ResourceSpec,
    SpaManifest,
    WorkloadManifest,
    export_json_schema,
    generate_json_schema,
    load_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "geronimo.v2.schema.json"
ADAPTER: TypeAdapter[WorkloadManifest] = TypeAdapter(WorkloadManifest)


class TestResourceSpec:
    """Tests for ResourceSpec bounds and validation."""

    def test_defaults(self):
        spec = ResourceSpec()
        assert spec.cpu == "500m"
        assert spec.memory == "1Gi"
        assert spec.gpu is None
        assert spec.min_replicas == 1
        assert spec.max_replicas == 3

    @pytest.mark.parametrize("cpu", ["100m", "500m", "4000m", "0.1", "0.5", "1", "2.5", "4", "4.0"])
    def test_valid_cpu(self, cpu: str):
        spec = ResourceSpec(cpu=cpu)
        assert spec.cpu == cpu

    @pytest.mark.parametrize(
        "cpu",
        ["99m", "0m", "4001m", "0.05", "0.099", "4.001", "4.5", "abc", "-100m", "100M", "1.5m", ""],
    )
    def test_invalid_cpu(self, cpu: str):
        with pytest.raises(ValidationError):
            ResourceSpec(cpu=cpu)

    @pytest.mark.parametrize("memory", ["128Mi", "512Mi", "8192Mi", "1Gi", "4Gi", "8Gi"])
    def test_valid_memory(self, memory: str):
        spec = ResourceSpec(memory=memory)
        assert spec.memory == memory

    @pytest.mark.parametrize(
        "memory",
        ["127Mi", "0Mi", "8193Mi", "0Gi", "9Gi", "1G", "1024", "1.5Gi", "-512Mi", ""],
    )
    def test_invalid_memory(self, memory: str):
        with pytest.raises(ValidationError):
            ResourceSpec(memory=memory)

    def test_gpu_optional_string(self):
        spec = ResourceSpec(gpu="nvidia-tesla-t4")
        assert spec.gpu == "nvidia-tesla-t4"

    @pytest.mark.parametrize(
        ("min_replicas", "max_replicas"),
        [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)],
    )
    def test_valid_replicas(self, min_replicas: int, max_replicas: int):
        spec = ResourceSpec(min_replicas=min_replicas, max_replicas=max_replicas)
        assert spec.min_replicas == min_replicas
        assert spec.max_replicas == max_replicas

    @pytest.mark.parametrize(
        ("min_replicas", "max_replicas"),
        [(0, 1), (1, 4), (4, 4), (2, 1), (3, 2), (-1, 1)],
    )
    def test_invalid_replicas(self, min_replicas: int, max_replicas: int):
        with pytest.raises(ValidationError):
            ResourceSpec(min_replicas=min_replicas, max_replicas=max_replicas)

    def test_rejects_extra_fields(self):
        with pytest.raises(ValidationError):
            ResourceSpec(storage="10Gi")  # type: ignore[call-arg]


class TestBaseWorkloadFields:
    """Tests for shared fields across all workload manifests."""

    @pytest.mark.parametrize("name", ["ab", "my-app", "app1", "a" + "0" * 61 + "z"])
    def test_valid_names(self, name: str):
        manifest = ADAPTER.validate_python({"schema_version": "2", "type": "http", "name": name})
        assert manifest.name == name

    @pytest.mark.parametrize(
        "name",
        ["a", "MyApp", "1app", "app-", "-app", "app_1", "a" + "0" * 62 + "z", "", "my-app\n"],
    )
    def test_invalid_names(self, name: str):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python({"schema_version": "2", "type": "http", "name": name})

    def test_valid_env_and_secrets(self):
        manifest = ADAPTER.validate_python(
            {
                "schema_version": "2",
                "type": "http",
                "name": "my-service",
                "env": {"LOG_LEVEL": "info", "MODEL_V2": "prod"},
                "secrets": ["API_KEY", "DB_PASSWORD_2", "A"],
            }
        )
        assert manifest.env == {"LOG_LEVEL": "info", "MODEL_V2": "prod"}
        assert manifest.secrets == ["API_KEY", "DB_PASSWORD_2", "A"]

    @pytest.mark.parametrize(
        "bad_key",
        ["api_key", "API_KEY=secret", "API KEY", "1KEY", "API-KEY", "", "API_KEY\n", " API_KEY"],
    )
    def test_invalid_secret_keys(self, bad_key: str):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {
                    "schema_version": "2",
                    "type": "http",
                    "name": "my-service",
                    "secrets": [bad_key],
                }
            )

    @pytest.mark.parametrize(
        "bad_key",
        ["log_level", "LOG=LEVEL", "LOG LEVEL", "1VAR", "LOG-LEVEL", "", "LOG_LEVEL\n"],
    )
    def test_invalid_env_keys(self, bad_key: str):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {
                    "schema_version": "2",
                    "type": "http",
                    "name": "my-service",
                    "env": {bad_key: "val"},
                }
            )

    @pytest.mark.parametrize("bad_version", ["1", "3", 2, None])
    def test_rejects_invalid_schema_version(self, bad_version):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": bad_version, "type": "http", "name": "my-service"}
            )

    @pytest.mark.parametrize("bad_type", ["realtime", "worker", "", None])
    def test_rejects_unknown_type(self, bad_type):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": bad_type, "name": "my-service"}
            )

    def test_rejects_missing_type(self):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python({"schema_version": "2", "name": "my-service"})


class TestWorkloadManifests:
    """Tests for each discriminated workload manifest type."""

    def test_http_manifest_defaults_and_validation(self):
        manifest = ADAPTER.validate_python(
            {"schema_version": "2", "type": "http", "name": "price-api"}
        )
        assert isinstance(manifest, HttpManifest)
        assert manifest.schema_version == "2"
        assert manifest.type == "http"
        assert manifest.port == 8080
        assert manifest.health_path == "/healthz"
        assert manifest.predict_path == "/predict"
        assert manifest.dockerfile == "Dockerfile"
        assert manifest.resources == ResourceSpec()

    @pytest.mark.parametrize("field,bad_value", [("health_path", "healthz"), ("predict_path", "predict")])
    def test_http_paths_must_start_with_slash(self, field: str, bad_value: str):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "http", "name": "price-api", field: bad_value}
            )

    @pytest.mark.parametrize("port", [0, -1, 65536])
    def test_http_invalid_port(self, port: int):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "http", "name": "price-api", "port": port}
            )

    def test_http_rejects_extra_fields(self):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "http", "name": "price-api", "unknown": True}
            )

    def test_mcp_manifest_defaults_and_validation(self):
        manifest = ADAPTER.validate_python(
            {"schema_version": "2", "type": "mcp", "name": "comp-mcp"}
        )
        assert isinstance(manifest, McpManifest)
        assert manifest.port == 8080
        assert manifest.health_path == "/healthz"
        assert manifest.mcp_path == "/mcp"
        assert manifest.transport == "streamable-http"
        assert manifest.dockerfile == "Dockerfile"
        assert manifest.resources == ResourceSpec()

    def test_mcp_sse_transport(self):
        manifest = ADAPTER.validate_python(
            {"schema_version": "2", "type": "mcp", "name": "comp-mcp", "transport": "sse"}
        )
        assert isinstance(manifest, McpManifest)
        assert manifest.transport == "sse"

    def test_mcp_invalid_transport_and_paths(self):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "mcp", "name": "comp-mcp", "transport": "stdio"}
            )
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "mcp", "name": "comp-mcp", "mcp_path": "mcp"}
            )
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "mcp", "name": "comp-mcp", "health_path": "healthz"}
            )

    def test_mcp_rejects_extra_fields(self):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "mcp", "name": "comp-mcp", "predict_path": "/predict"}
            )

    def test_batch_manifest_defaults_and_validation(self):
        manifest = ADAPTER.validate_python(
            {
                "schema_version": "2",
                "type": "batch",
                "name": "geo-features",
                "entrypoint": "  python -m pipeline  ",
                "schedule": "0 2 * * *",
            }
        )
        assert isinstance(manifest, BatchManifest)
        assert manifest.entrypoint == "python -m pipeline"
        assert manifest.schedule == "0 2 * * *"
        assert manifest.timeout_seconds == 3600
        assert manifest.dockerfile == "Dockerfile"
        assert manifest.resources == ResourceSpec()

    def test_batch_requires_non_empty_entrypoint(self):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python({"schema_version": "2", "type": "batch", "name": "geo-features"})
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "batch", "name": "geo-features", "entrypoint": "   "}
            )

    @pytest.mark.parametrize("bad_schedule", ["", "0 2 * *", "0 2 * * * *", "hourly"])
    def test_batch_invalid_schedule(self, bad_schedule: str):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {
                    "schema_version": "2",
                    "type": "batch",
                    "name": "geo-features",
                    "entrypoint": "python run.py",
                    "schedule": bad_schedule,
                }
            )

    @pytest.mark.parametrize("timeout", [59, 0, 86401])
    def test_batch_invalid_timeout(self, timeout: int):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {
                    "schema_version": "2",
                    "type": "batch",
                    "name": "geo-features",
                    "entrypoint": "python run.py",
                    "timeout_seconds": timeout,
                }
            )

    def test_batch_timeout_bounds(self):
        assert ADAPTER.validate_python(
            {
                "schema_version": "2",
                "type": "batch",
                "name": "geo-features",
                "entrypoint": "python run.py",
                "timeout_seconds": 60,
            }
        ).timeout_seconds == 60
        assert ADAPTER.validate_python(
            {
                "schema_version": "2",
                "type": "batch",
                "name": "geo-features",
                "entrypoint": "python run.py",
                "timeout_seconds": 86400,
            }
        ).timeout_seconds == 86400

    def test_batch_rejects_extra_fields(self):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {
                    "schema_version": "2",
                    "type": "batch",
                    "name": "geo-features",
                    "entrypoint": "python run.py",
                    "port": 8080,
                }
            )

    def test_spa_manifest_defaults_and_validation(self):
        manifest = ADAPTER.validate_python(
            {
                "schema_version": "2",
                "type": "spa",
                "name": "comp-ui",
                "api_url_env_var": "VITE_API_URL",
            }
        )
        assert isinstance(manifest, SpaManifest)
        assert manifest.build_command == "npm run build"
        assert manifest.build_dir == "dist"
        assert manifest.api_url_env_var == "VITE_API_URL"

    @pytest.mark.parametrize("bad_field", ["port", "dockerfile", "resources", "gpu"])
    def test_spa_rejects_container_fields(self, bad_field: str):
        payload = {"schema_version": "2", "type": "spa", "name": "comp-ui", bad_field: "x"}
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(payload)

    @pytest.mark.parametrize("bad_dir", ["", "   ", "/dist", "../dist", "dist/../out", ".."])
    def test_spa_invalid_build_dir(self, bad_dir: str):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "spa", "name": "comp-ui", "build_dir": bad_dir}
            )

    def test_spa_invalid_build_command_and_api_url_env_var(self):
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "spa", "name": "comp-ui", "build_command": "  "}
            )
        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                {"schema_version": "2", "type": "spa", "name": "comp-ui", "api_url_env_var": "vite_api_url"}
            )


class TestLoadManifest:
    """Tests for YAML manifest loading."""

    def test_load_valid_manifests(self, tmp_path: Path):
        cases = [
            (
                "http.yaml",
                'schema_version: "2"\ntype: http\nname: price-api\nenv:\n  FOO: "${BAR}"\n',
                HttpManifest,
            ),
            ("mcp.yaml", 'schema_version: "2"\ntype: mcp\nname: comp-mcp\n', McpManifest),
            (
                "batch.yaml",
                'schema_version: "2"\ntype: batch\nname: geo-job\nentrypoint: python run.py\n',
                BatchManifest,
            ),
            ("spa.yaml", 'schema_version: "2"\ntype: spa\nname: comp-ui\n', SpaManifest),
        ]
        for filename, content, expected_cls in cases:
            manifest_file = tmp_path / filename
            manifest_file.write_text(content, encoding="utf-8")
            loaded = load_manifest(manifest_file)
            assert isinstance(loaded, expected_cls)

        # Confirm no env-var interpolation occurs
        http_loaded = load_manifest(tmp_path / "http.yaml")
        assert http_loaded.env == {"FOO": "${BAR}"}

    def test_missing_file_raises_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_manifest(tmp_path / "missing.yaml")

    def test_directory_raises_manifest_validation_error(self, tmp_path: Path):
        with pytest.raises(ManifestValidationError) as exc_info:
            load_manifest(tmp_path)
        assert len(exc_info.value.errors) == 1
        assert set(exc_info.value.errors[0].keys()) == {"loc", "msg", "type"}

    def test_invalid_yaml_raises_manifest_validation_error(self, tmp_path: Path):
        bad_file = tmp_path / "bad.yaml"
        bad_file.write_text("schema_version: [unclosed\n", encoding="utf-8")
        with pytest.raises(ManifestValidationError) as exc_info:
            load_manifest(bad_file)
        assert exc_info.value.errors[0]["type"] == "yaml_error"

    def test_empty_file_raises_manifest_validation_error(self, tmp_path: Path):
        empty_file = tmp_path / "empty.yaml"
        empty_file.write_text("", encoding="utf-8")
        with pytest.raises(ManifestValidationError) as exc_info:
            load_manifest(empty_file)
        assert exc_info.value.errors[0]["type"] == "empty_file"

    def test_non_mapping_root_raises_manifest_validation_error(self, tmp_path: Path):
        list_file = tmp_path / "list.yaml"
        list_file.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ManifestValidationError) as exc_info:
            load_manifest(list_file)
        assert exc_info.value.errors[0]["type"] == "invalid_root"

    def test_validation_failure_populates_errors(self, tmp_path: Path):
        invalid_file = tmp_path / "invalid.yaml"
        invalid_file.write_text(
            'schema_version: "2"\ntype: http\nname: BadName\nunknown_field: 1\n',
            encoding="utf-8",
        )
        with pytest.raises(ManifestValidationError) as exc_info:
            load_manifest(invalid_file)
        assert len(exc_info.value.errors) >= 2
        for err in exc_info.value.errors:
            assert set(err.keys()) == {"loc", "msg", "type"}
            assert all(isinstance(v, str) for v in err.values())


class TestSchemaExport:
    """Tests for JSON Schema generation and committed schema freshness."""

    def test_committed_schema_matches_generated(self):
        assert SCHEMA_PATH.exists(), f"Missing committed schema at {SCHEMA_PATH}"
        generated = generate_json_schema()
        assert generated["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        raw = SCHEMA_PATH.read_text(encoding="utf-8")
        assert json.loads(raw) == generated
        assert raw == json.dumps(generated, indent=2, sort_keys=True) + "\n"

    def test_export_json_schema_writes_file(self, tmp_path: Path):
        out = tmp_path / "nested" / "schema.json"
        returned = export_json_schema(out)
        assert returned == out
        assert out.exists()
        raw = out.read_text(encoding="utf-8")
        expected = json.dumps(generate_json_schema(), indent=2, sort_keys=True) + "\n"
        assert raw == expected
