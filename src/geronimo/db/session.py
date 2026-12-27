"""PgBouncer-safe async SQLAlchemy engine cache and session dependencies.

Requires: pip install geronimo[postgres]
"""

from collections.abc import AsyncIterator
from typing import Any, Optional

from geronimo.db.config import DatabaseRuntimeSettings
from geronimo.db.exceptions import (
    DatabaseConfigurationError,
    QueryTimeoutError,
    is_statement_timeout_error,
)

_MIN_TIMEOUT_MS = 100
_engines: dict[tuple[str, str, int], Any] = {}
_session_factories: dict[tuple[str, str, int], Any] = {}


def _import_sqlalchemy_asyncio() -> tuple[Any, Any, Any]:
    """Lazily import SQLAlchemy asyncio helpers."""
    try:
        from sqlalchemy import text
        from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    except ImportError as exc:
        raise ImportError(
            "SQLAlchemy asyncio dependencies are not installed. "
            "Install with: pip install geronimo[postgres]"
        ) from exc
    return create_async_engine, async_sessionmaker, text


def _resolve_timeout_ms(
    settings: DatabaseRuntimeSettings, timeout_ms: Optional[int]
) -> int:
    """Resolve and validate the per-transaction statement timeout in milliseconds."""
    effective_timeout_ms = (
        settings.query_timeout_ms if timeout_ms is None else timeout_ms
    )
    if isinstance(effective_timeout_ms, bool) or effective_timeout_ms < _MIN_TIMEOUT_MS:
        raise DatabaseConfigurationError(
            f"query timeout_ms must be an integer >= {_MIN_TIMEOUT_MS}, "
            f"got {effective_timeout_ms!r}."
        )
    return int(effective_timeout_ms)


def _get_session_factory(role: str, dsn: str, pool_size: int) -> tuple[Any, Any]:
    """Return a cached async sessionmaker for *(role, dsn, pool_size)* and ``text``."""
    create_async_engine, async_sessionmaker, text = _import_sqlalchemy_asyncio()
    key = (role, dsn, pool_size)
    engine = _engines.get(key)
    session_factory = _session_factories.get(key)
    if engine is None or session_factory is None:
        engine = create_async_engine(
            dsn,
            pool_size=pool_size,
            pool_pre_ping=True,
            connect_args={"statement_cache_size": 0},
        )
        session_factory = async_sessionmaker(engine, expire_on_commit=False)
        _engines[key] = engine
        _session_factories[key] = session_factory
    return session_factory, text


async def _configure_session(
    session: Any, text: Any, timeout_ms: int, *, read_only: bool
) -> None:
    """Apply transaction-local read-only and statement_timeout settings."""
    if read_only:
        await session.execute(text("SET LOCAL TRANSACTION READ ONLY"))
    await session.execute(text(f"SET LOCAL statement_timeout = '{timeout_ms}ms'"))


def _prepare_session(
    *, role: str, dsn: Optional[str], env_var: str, fn_name: str, timeout_ms: Optional[int], settings: DatabaseRuntimeSettings
) -> tuple[Any, Any, int]:
    """Validate DSN/timeout and return ``(session_factory, text, timeout_ms)``."""
    if not dsn:
        raise DatabaseConfigurationError(
            f"{env_var} environment variable must be set to use {fn_name}()."
        )
    effective_timeout_ms = _resolve_timeout_ms(settings, timeout_ms)
    session_factory, text = _get_session_factory(role, dsn, settings.pool_size)
    return session_factory, text, effective_timeout_ms


async def get_ro_session(timeout_ms: Optional[int] = None) -> AsyncIterator[Any]:
    """Yield a read-only async session with ``SET LOCAL statement_timeout`` applied.

    Note:
        When wired directly as ``Depends(get_ro_session)``, FastAPI exposes
        ``timeout_ms`` as a public query parameter. In production endpoints,
        prefer wrapping this in a zero-argument dependency (e.g.,
        ``async def db(): async for s in get_ro_session(): yield s``) or
        passing a fixed server-side ``timeout_ms``. Values below 100ms are
        rejected to prevent disabling PostgreSQL's ``statement_timeout``.
    """
    settings = DatabaseRuntimeSettings.from_env()
    session_factory, text, effective_timeout_ms = _prepare_session(
        role="ro",
        dsn=settings.ro_url,
        env_var="GERONIMO_DB_RO_URL",
        fn_name="get_ro_session",
        timeout_ms=timeout_ms,
        settings=settings,
    )
    async with session_factory() as session:
        try:
            async with session.begin():
                await _configure_session(
                    session, text, effective_timeout_ms, read_only=True
                )
                yield session
        except Exception as exc:
            if is_statement_timeout_error(exc):
                raise QueryTimeoutError(timeout_ms=effective_timeout_ms) from exc
            raise


async def get_rw_session(timeout_ms: Optional[int] = None) -> AsyncIterator[Any]:
    """Yield a read-write async session with ``SET LOCAL statement_timeout`` applied.

    Note:
        When wired directly as ``Depends(get_rw_session)``, FastAPI exposes
        ``timeout_ms`` as a public query parameter. In production endpoints,
        prefer wrapping this in a zero-argument dependency (e.g.,
        ``async def db(): async for s in get_rw_session(): yield s``) or
        passing a fixed server-side ``timeout_ms``. Values below 100ms are
        rejected to prevent disabling PostgreSQL's ``statement_timeout``.
    """
    settings = DatabaseRuntimeSettings.from_env()
    session_factory, text, effective_timeout_ms = _prepare_session(
        role="rw",
        dsn=settings.rw_url,
        env_var="GERONIMO_DB_URL",
        fn_name="get_rw_session",
        timeout_ms=timeout_ms,
        settings=settings,
    )
    async with session_factory() as session:
        try:
            async with session.begin():
                await _configure_session(
                    session, text, effective_timeout_ms, read_only=False
                )
                yield session
        except Exception as exc:
            if is_statement_timeout_error(exc):
                raise QueryTimeoutError(timeout_ms=effective_timeout_ms) from exc
            raise


async def get_analytical_session() -> AsyncIterator[Any]:
    """Yield an async session against the analytical database and optional schema."""
    settings = DatabaseRuntimeSettings.from_env()
    if not settings.analytical_url:
        raise DatabaseConfigurationError(
            "GERONIMO_ANALYTICAL_DB_URL environment variable must be set to use "
            "get_analytical_session()."
        )

    session_factory, text = _get_session_factory(
        "analytical", settings.analytical_url, settings.pool_size
    )

    async with session_factory() as session:
        async with session.begin():
            if settings.analytical_schema:
                await session.execute(
                    text(f'SET LOCAL search_path TO "{settings.analytical_schema}", public')
                )
            yield session


async def dispose_engines() -> None:
    """Dispose all cached async engines and clear engine/sessionmaker caches.

    If disposing one or more engines fails, all remaining engines are still
    disposed before propagating the single error or an ``ExceptionGroup``.
    """
    engines = list(_engines.values())
    _engines.clear()
    _session_factories.clear()
    errors: list[Exception] = []
    for engine in engines:
        try:
            await engine.dispose()
        except Exception as exc:
            errors.append(exc)
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise ExceptionGroup("Failed to dispose one or more database engines", errors)
