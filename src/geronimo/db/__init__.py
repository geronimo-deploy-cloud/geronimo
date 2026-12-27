"""Runtime database helpers for GDC-injected PostgreSQL connections."""

from geronimo.db.config import DatabaseRuntimeSettings
from geronimo.db.exceptions import (
    DatabaseConfigurationError,
    QueryTimeoutError,
    is_statement_timeout_error,
    register_db_exception_handlers,
)
from geronimo.db.session import (
    dispose_engines,
    get_analytical_session,
    get_ro_session,
    get_rw_session,
)

__all__ = [
    "DatabaseRuntimeSettings",
    "DatabaseConfigurationError",
    "QueryTimeoutError",
    "is_statement_timeout_error",
    "register_db_exception_handlers",
    "get_ro_session",
    "get_rw_session",
    "get_analytical_session",
    "dispose_engines",
]
