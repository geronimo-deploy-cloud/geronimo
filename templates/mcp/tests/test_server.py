"""Starter tests for the {{name}} MCP server."""

import asyncio

from starlette.testclient import TestClient

from src.server import app, mcp


def test_healthz() -> None:
    with TestClient(app) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_tool_registered_with_docstring() -> None:
    tools = asyncio.run(mcp.list_tools())
    assert len(tools) >= 1
    for tool in tools:
        assert tool.description and tool.description.strip()
