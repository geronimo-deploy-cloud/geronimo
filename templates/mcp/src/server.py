"""FastMCP Streamable HTTP server entrypoint for {{name}}."""

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

mcp = FastMCP("{{name}}")


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(request: Request) -> JSONResponse:
    """Liveness and readiness probe endpoint."""
    return JSONResponse({"status": "ok"})


@mcp.tool()
def echo(message: str) -> dict[str, str]:
    """Echo a message along with the server name for connectivity checks."""
    return {"server": "{{name}}", "message": message}


app = mcp.http_app(path="/mcp", transport="streamable-http")
