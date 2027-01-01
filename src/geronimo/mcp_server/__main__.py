"""Run the Geronimo Cloud FastMCP server over stdio."""

from geronimo.mcp_server.server import mcp

if __name__ == "__main__":
    mcp.run(transport="stdio")
