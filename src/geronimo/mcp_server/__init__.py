"""Thin stdio FastMCP server wrapping Geronimo Deploy Cloud."""

from geronimo.mcp_server.server import create_server, mcp

__all__ = ["create_server", "mcp"]
