"""Runtime database exceptions and FastAPI error handlers."""

from typing import Any, Optional


class DatabaseConfigurationError(RuntimeError):
    """Raised when required database runtime configuration is missing or invalid."""


class QueryTimeoutError(RuntimeError):
    """Raised when a PostgreSQL query is cancelled due to statement_timeout (SQLSTATE 57014)."""

    timeout_ms: int

    def __init__(self, timeout_ms: int, message: Optional[str] = None) -> None:
        self.timeout_ms = timeout_ms
        super().__init__(message or f"Database query exceeded {timeout_ms}ms timeout")


def is_statement_timeout_error(exc: BaseException) -> bool:
    """Return True if *exc* represents a PostgreSQL statement timeout cancellation."""
    orig = getattr(exc, "orig", exc)
    return (
        getattr(orig, "sqlstate", None) == "57014"
        or orig.__class__.__name__ == "QueryCanceledError"
    )


def register_db_exception_handlers(app: Any) -> None:
    """Register FastAPI exception handlers mapping database timeouts to HTTP 504."""
    from fastapi.responses import JSONResponse

    async def _handle_query_timeout(_request: Any, exc: QueryTimeoutError) -> JSONResponse:
        return JSONResponse(
            status_code=504,
            content={
                "error": {
                    "code": "QUERY_TIMEOUT",
                    "message": f"Database query exceeded {exc.timeout_ms}ms timeout",
                    "timeout_ms": exc.timeout_ms,
                }
            },
        )

    app.add_exception_handler(QueryTimeoutError, _handle_query_timeout)
