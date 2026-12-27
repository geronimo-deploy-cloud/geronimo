"""Offline unit tests for geronimo.db runtime helpers."""

import asyncio
import sys
import tomllib
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

import geronimo.db as geronimo_db
from geronimo.db import (
    DatabaseConfigurationError,
    DatabaseRuntimeSettings,
    QueryTimeoutError,
    dispose_engines,
    get_analytical_session,
    get_ro_session,
    get_rw_session,
    is_statement_timeout_error,
    register_db_exception_handlers,
)
from geronimo.db import session as db_session


_DB_ENV_VARS = (
    "GERONIMO_DB_ENGINE",
    "GERONIMO_DB_RO_URL",
    "GERONIMO_DB_URL",
    "GERONIMO_DB_QUERY_TIMEOUT_MS",
    "GERONIMO_DB_POOL_SIZE",
    "GERONIMO_ANALYTICAL_DB_URL",
    "GERONIMO_ANALYTICAL_SCHEMA",
)


class _AsyncCtx:
    """Minimal async context manager wrapping a return value."""

    def __init__(self, value=None):
        self._value = value

    async def __aenter__(self):
        return self._value

    async def __aexit__(self, exc_type, exc, tb):
        return False


class QueryCanceledError(Exception):
    """Fake asyncpg QueryCanceledError for offline tests."""


@pytest.fixture(autouse=True)
def _clean_env_and_engines(monkeypatch):
    for name in _DB_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    db_session._engines.clear()
    db_session._session_factories.clear()
    yield
    db_session._engines.clear()
    db_session._session_factories.clear()


@pytest.fixture
def fake_sqlalchemy(monkeypatch):
    """Install fake sqlalchemy and sqlalchemy.ext.asyncio modules."""
    executed_sql: list[str] = []
    engine_calls: list[dict] = []
    created_engines: list[MagicMock] = []
    sessionmaker_calls: list[MagicMock] = []
    active_session = MagicMock()

    async def _execute(stmt):
        executed_sql.append(str(stmt))

    active_session.execute = AsyncMock(side_effect=_execute)
    active_session.begin = MagicMock(return_value=_AsyncCtx())

    def _create_async_engine(dsn, **kwargs):
        engine = MagicMock()
        engine.dsn = dsn
        engine.kwargs = kwargs
        engine.dispose = AsyncMock()
        engine_calls.append({"dsn": dsn, **kwargs})
        created_engines.append(engine)
        return engine

    def _async_sessionmaker(engine, expire_on_commit=False):
        sessionmaker_calls.append(engine)

        def _factory():
            return _AsyncCtx(active_session)

        return _factory

    sa_mod = types.ModuleType("sqlalchemy")
    sa_mod.text = lambda sql: sql

    sa_ext_mod = types.ModuleType("sqlalchemy.ext")
    sa_asyncio_mod = types.ModuleType("sqlalchemy.ext.asyncio")
    sa_asyncio_mod.create_async_engine = _create_async_engine
    sa_asyncio_mod.async_sessionmaker = _async_sessionmaker
    sa_ext_mod.asyncio = sa_asyncio_mod
    sa_mod.ext = sa_ext_mod

    monkeypatch.setitem(sys.modules, "sqlalchemy", sa_mod)
    monkeypatch.setitem(sys.modules, "sqlalchemy.ext", sa_ext_mod)
    monkeypatch.setitem(sys.modules, "sqlalchemy.ext.asyncio", sa_asyncio_mod)

    return types.SimpleNamespace(
        executed_sql=executed_sql,
        engine_calls=engine_calls,
        created_engines=created_engines,
        sessionmaker_calls=sessionmaker_calls,
        session=active_session,
    )


def test_public_exports():
    expected = {
        "DatabaseRuntimeSettings",
        "DatabaseConfigurationError",
        "QueryTimeoutError",
        "is_statement_timeout_error",
        "register_db_exception_handlers",
        "get_ro_session",
        "get_rw_session",
        "get_analytical_session",
        "dispose_engines",
    }
    assert set(geronimo_db.__all__) == expected
    for name in expected:
        assert hasattr(geronimo_db, name)


def test_pyproject_postgres_optional_dependency():
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    extras = data["project"]["optional-dependencies"]
    assert extras["postgres"] == [
        "asyncpg>=0.29.0",
        "sqlalchemy[asyncio]>=2.0.25",
    ]
    assert "geronimo[postgres]" in extras["all"]
    core_deps = " ".join(data["project"]["dependencies"]).lower()
    assert "asyncpg" not in core_deps
    assert "sqlalchemy" not in core_deps


def test_settings_defaults():
    settings = DatabaseRuntimeSettings.from_env()
    assert settings.engine == "postgres"
    assert settings.ro_url is None
    assert settings.rw_url is None
    assert settings.query_timeout_ms == 5000
    assert settings.pool_size == 10
    assert settings.analytical_url is None
    assert settings.analytical_schema is None


def test_settings_from_env_parses_all_vars(monkeypatch):
    monkeypatch.setenv("GERONIMO_DB_ENGINE", "postgres")
    monkeypatch.setenv("GERONIMO_DB_RO_URL", "postgresql+asyncpg://ro@db/app")
    monkeypatch.setenv("GERONIMO_DB_URL", "postgresql+asyncpg://rw@db/app")
    monkeypatch.setenv("GERONIMO_DB_QUERY_TIMEOUT_MS", "2500")
    monkeypatch.setenv("GERONIMO_DB_POOL_SIZE", "4")
    monkeypatch.setenv("GERONIMO_ANALYTICAL_DB_URL", "postgresql+asyncpg://an@olap/wh")
    monkeypatch.setenv("GERONIMO_ANALYTICAL_SCHEMA", "analytics_v2")

    settings = DatabaseRuntimeSettings.from_env()
    assert settings.engine == "postgres"
    assert settings.ro_url == "postgresql+asyncpg://ro@db/app"
    assert settings.rw_url == "postgresql+asyncpg://rw@db/app"
    assert settings.query_timeout_ms == 2500
    assert settings.pool_size == 4
    assert settings.analytical_url == "postgresql+asyncpg://an@olap/wh"
    assert settings.analytical_schema == "analytics_v2"


def test_settings_empty_env_vars_treated_as_unset(monkeypatch):
    for name in _DB_ENV_VARS:
        monkeypatch.setenv(name, "")

    settings = DatabaseRuntimeSettings.from_env()
    assert settings.engine == "postgres"
    assert settings.ro_url is None
    assert settings.rw_url is None
    assert settings.query_timeout_ms == 5000
    assert settings.pool_size == 10
    assert settings.analytical_url is None
    assert settings.analytical_schema is None


@pytest.mark.parametrize(
    "bad_schema",
    [
        "Analytics",
        "1schema",
        "bad-schema",
        'public"; DROP TABLE users; --',
        "valid\n",
        "a" * 64,
    ],
)
def test_settings_rejects_invalid_analytical_schema(monkeypatch, bad_schema):
    monkeypatch.setenv("GERONIMO_ANALYTICAL_SCHEMA", bad_schema)
    with pytest.raises(DatabaseConfigurationError):
        DatabaseRuntimeSettings.from_env()


@pytest.mark.parametrize("good_schema", ["a", "_internal", "analytics_2", "a" * 63])
def test_settings_accepts_valid_analytical_schema(monkeypatch, good_schema):
    monkeypatch.setenv("GERONIMO_ANALYTICAL_SCHEMA", good_schema)
    assert DatabaseRuntimeSettings.from_env().analytical_schema == good_schema


def test_settings_numeric_bounds():
    with pytest.raises(ValidationError):
        DatabaseRuntimeSettings(query_timeout_ms=99)
    with pytest.raises(ValidationError):
        DatabaseRuntimeSettings(pool_size=0)


def test_missing_dsn_raises_configuration_error():
    async def _run():
        with pytest.raises(DatabaseConfigurationError, match="GERONIMO_DB_RO_URL"):
            async for _ in get_ro_session():
                pass
        with pytest.raises(DatabaseConfigurationError, match="GERONIMO_DB_URL"):
            async for _ in get_rw_session():
                pass
        with pytest.raises(DatabaseConfigurationError, match="GERONIMO_ANALYTICAL_DB_URL"):
            async for _ in get_analytical_session():
                pass

    asyncio.run(_run())


def test_missing_sqlalchemy_raises_actionable_import_error(monkeypatch):
    monkeypatch.setenv("GERONIMO_DB_RO_URL", "postgresql+asyncpg://ro@db/app")
    monkeypatch.setitem(sys.modules, "sqlalchemy", None)
    monkeypatch.setitem(sys.modules, "sqlalchemy.ext.asyncio", None)

    async def _run():
        with pytest.raises(ImportError, match=r"geronimo\[postgres\]"):
            async for _ in get_ro_session():
                pass

    asyncio.run(_run())


def test_ro_session_sets_read_only_and_timeout_and_pgbouncer_args(monkeypatch, fake_sqlalchemy):
    monkeypatch.setenv("GERONIMO_DB_RO_URL", "postgresql+asyncpg://ro@db/app")
    monkeypatch.setenv("GERONIMO_DB_QUERY_TIMEOUT_MS", "3200")
    monkeypatch.setenv("GERONIMO_DB_POOL_SIZE", "7")

    async def _run():
        async for sess in get_ro_session():
            assert sess is fake_sqlalchemy.session

    asyncio.run(_run())

    assert fake_sqlalchemy.engine_calls == [
        {
            "dsn": "postgresql+asyncpg://ro@db/app",
            "pool_size": 7,
            "pool_pre_ping": True,
            "connect_args": {"statement_cache_size": 0},
        }
    ]
    assert fake_sqlalchemy.executed_sql == [
        "SET LOCAL TRANSACTION READ ONLY",
        "SET LOCAL statement_timeout = '3200ms'",
    ]


def test_ro_session_timeout_override(monkeypatch, fake_sqlalchemy):
    monkeypatch.setenv("GERONIMO_DB_RO_URL", "postgresql+asyncpg://ro@db/app")

    async def _run():
        async for _ in get_ro_session(timeout_ms=1500):
            pass

    asyncio.run(_run())

    assert fake_sqlalchemy.executed_sql == [
        "SET LOCAL TRANSACTION READ ONLY",
        "SET LOCAL statement_timeout = '1500ms'",
    ]


def test_rw_session_sets_timeout_without_read_only(monkeypatch, fake_sqlalchemy):
    monkeypatch.setenv("GERONIMO_DB_URL", "postgresql+asyncpg://rw@db/app")
    monkeypatch.setenv("GERONIMO_DB_QUERY_TIMEOUT_MS", "4000")
    monkeypatch.setenv("GERONIMO_DB_POOL_SIZE", "3")

    async def _run():
        async for sess in get_rw_session():
            assert sess is fake_sqlalchemy.session

    asyncio.run(_run())

    assert fake_sqlalchemy.engine_calls == [
        {
            "dsn": "postgresql+asyncpg://rw@db/app",
            "pool_size": 3,
            "pool_pre_ping": True,
            "connect_args": {"statement_cache_size": 0},
        }
    ]
    assert fake_sqlalchemy.executed_sql == [
        "SET LOCAL statement_timeout = '4000ms'",
    ]


def test_analytical_session_sets_search_path_when_configured(monkeypatch, fake_sqlalchemy):
    monkeypatch.setenv("GERONIMO_ANALYTICAL_DB_URL", "postgresql+asyncpg://an@olap/wh")
    monkeypatch.setenv("GERONIMO_ANALYTICAL_SCHEMA", "feat_store")

    async def _run():
        async for sess in get_analytical_session():
            assert sess is fake_sqlalchemy.session

    asyncio.run(_run())

    assert fake_sqlalchemy.executed_sql == [
        'SET LOCAL search_path TO "feat_store", public',
    ]


def test_analytical_session_skips_search_path_when_unset(monkeypatch, fake_sqlalchemy):
    monkeypatch.setenv("GERONIMO_ANALYTICAL_DB_URL", "postgresql+asyncpg://an@olap/wh")

    async def _run():
        async for _ in get_analytical_session():
            pass

    asyncio.run(_run())

    assert fake_sqlalchemy.executed_sql == []


def test_engine_cache_key_and_dispose(monkeypatch, fake_sqlalchemy):
    monkeypatch.setenv("GERONIMO_DB_RO_URL", "postgresql+asyncpg://shared@db/app")
    monkeypatch.setenv("GERONIMO_DB_URL", "postgresql+asyncpg://shared@db/app")
    monkeypatch.setenv("GERONIMO_DB_POOL_SIZE", "5")

    async def _run():
        async for _ in get_ro_session():
            pass
        async for _ in get_ro_session():
            pass
        assert len(fake_sqlalchemy.created_engines) == 1
        assert len(fake_sqlalchemy.sessionmaker_calls) == 1

        # Different role with same DSN and pool_size creates a separate engine
        async for _ in get_rw_session():
            pass
        assert len(fake_sqlalchemy.created_engines) == 2
        assert len(fake_sqlalchemy.sessionmaker_calls) == 2

        # Different pool_size creates a separate engine
        monkeypatch.setenv("GERONIMO_DB_POOL_SIZE", "8")
        async for _ in get_ro_session():
            pass
        assert len(fake_sqlalchemy.created_engines) == 3
        assert len(fake_sqlalchemy.sessionmaker_calls) == 3

        await dispose_engines()

    asyncio.run(_run())

    assert db_session._engines == {}
    assert db_session._session_factories == {}
    for engine in fake_sqlalchemy.created_engines:
        engine.dispose.assert_awaited_once()


@pytest.mark.parametrize("bad_timeout", [0, 99, -1, False, True])
def test_invalid_timeout_ms_override_rejected(monkeypatch, fake_sqlalchemy, bad_timeout):
    monkeypatch.setenv("GERONIMO_DB_RO_URL", "postgresql+asyncpg://ro@db/app")
    monkeypatch.setenv("GERONIMO_DB_URL", "postgresql+asyncpg://rw@db/app")

    async def _run():
        with pytest.raises(DatabaseConfigurationError, match=">= 100"):
            async for _ in get_ro_session(timeout_ms=bad_timeout):
                pass
        with pytest.raises(DatabaseConfigurationError, match=">= 100"):
            async for _ in get_rw_session(timeout_ms=bad_timeout):
                pass

    asyncio.run(_run())

    assert fake_sqlalchemy.created_engines == []
    assert fake_sqlalchemy.executed_sql == []


def test_dispose_engines_continues_after_single_failure(monkeypatch, fake_sqlalchemy):
    monkeypatch.setenv("GERONIMO_DB_RO_URL", "postgresql+asyncpg://ro@db/app")
    monkeypatch.setenv("GERONIMO_DB_URL", "postgresql+asyncpg://rw@db/app")

    async def _run():
        async for _ in get_ro_session():
            pass
        async for _ in get_rw_session():
            pass

        first, second = fake_sqlalchemy.created_engines
        first.dispose = AsyncMock(side_effect=RuntimeError("first failed"))

        with pytest.raises(RuntimeError, match="first failed"):
            await dispose_engines()

        first.dispose.assert_awaited_once()
        second.dispose.assert_awaited_once()

    asyncio.run(_run())

    assert db_session._engines == {}
    assert db_session._session_factories == {}


def test_dispose_engines_collects_multiple_failures(monkeypatch, fake_sqlalchemy):
    monkeypatch.setenv("GERONIMO_DB_RO_URL", "postgresql+asyncpg://ro@db/app")
    monkeypatch.setenv("GERONIMO_DB_URL", "postgresql+asyncpg://rw@db/app")
    monkeypatch.setenv("GERONIMO_ANALYTICAL_DB_URL", "postgresql+asyncpg://an@olap/wh")

    async def _run():
        async for _ in get_ro_session():
            pass
        async for _ in get_rw_session():
            pass
        async for _ in get_analytical_session():
            pass

        first, second, third = fake_sqlalchemy.created_engines
        first.dispose = AsyncMock(side_effect=RuntimeError("first failed"))
        third.dispose = AsyncMock(side_effect=RuntimeError("third failed"))

        with pytest.raises(ExceptionGroup) as exc_info:
            await dispose_engines()

        assert [str(e) for e in exc_info.value.exceptions] == [
            "first failed",
            "third failed",
        ]
        first.dispose.assert_awaited_once()
        second.dispose.assert_awaited_once()
        third.dispose.assert_awaited_once()

    asyncio.run(_run())

    assert db_session._engines == {}
    assert db_session._session_factories == {}


def test_is_statement_timeout_error():
    direct_sqlstate = Exception("cancelled")
    direct_sqlstate.sqlstate = "57014"  # type: ignore[attr-defined]
    assert is_statement_timeout_error(direct_sqlstate) is True

    wrapped_sqlstate = RuntimeError("dbapi error")
    wrapped_sqlstate.orig = direct_sqlstate  # type: ignore[attr-defined]
    assert is_statement_timeout_error(wrapped_sqlstate) is True

    assert is_statement_timeout_error(QueryCanceledError("timeout")) is True

    wrapped_name = RuntimeError("dbapi error")
    wrapped_name.orig = QueryCanceledError("timeout")  # type: ignore[attr-defined]
    assert is_statement_timeout_error(wrapped_name) is True

    other_sqlstate = Exception("unique violation")
    other_sqlstate.sqlstate = "23505"  # type: ignore[attr-defined]
    assert is_statement_timeout_error(other_sqlstate) is False
    assert is_statement_timeout_error(ValueError("nope")) is False


def test_ro_and_rw_sessions_translate_timeout_errors(monkeypatch, fake_sqlalchemy):
    monkeypatch.setenv("GERONIMO_DB_RO_URL", "postgresql+asyncpg://ro@db/app")
    monkeypatch.setenv("GERONIMO_DB_URL", "postgresql+asyncpg://rw@db/app")

    async def _run():
        with pytest.raises(QueryTimeoutError) as ro_exc:
            gen = get_ro_session(timeout_ms=1234)
            await anext(gen)
            err = RuntimeError("wrapped")
            err.orig = QueryCanceledError("canceling statement due to statement timeout")  # type: ignore[attr-defined]
            await gen.athrow(err)
        assert ro_exc.value.timeout_ms == 1234

        with pytest.raises(QueryTimeoutError) as rw_exc:
            gen = get_rw_session(timeout_ms=2222)
            await anext(gen)
            err = Exception("canceling statement")
            err.sqlstate = "57014"  # type: ignore[attr-defined]
            await gen.athrow(err)
        assert rw_exc.value.timeout_ms == 2222

        # Non-timeout errors propagate untouched
        with pytest.raises(ValueError, match="boom"):
            gen = get_ro_session()
            await anext(gen)
            await gen.athrow(ValueError("boom"))

    asyncio.run(_run())


def test_register_db_exception_handlers_returns_504():
    app = FastAPI()
    register_db_exception_handlers(app)

    @app.get("/slow")
    async def slow():
        raise QueryTimeoutError(timeout_ms=2500)

    client = TestClient(app)
    resp = client.get("/slow")
    assert resp.status_code == 504
    assert resp.json() == {
        "error": {
            "code": "QUERY_TIMEOUT",
            "message": "Database query exceeded 2500ms timeout",
            "timeout_ms": 2500,
        }
    }
