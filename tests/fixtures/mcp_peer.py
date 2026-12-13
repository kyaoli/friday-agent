"""Deterministic protocol peer. Only runs as a subprocess in MCP tests."""

import os
import sys

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from starlette.responses import PlainTextResponse

server = FastMCP("friday-mcp-test")
anchors = {}


@server.tool()
def search(query: str) -> dict:
    anchors["doc1"] = query
    return {"source_id": "doc1"}


@server.tool(annotations=ToolAnnotations(readOnlyHint=True))
def read(source_id: str) -> dict:
    return {"content": anchors[source_id]}


@server.tool()
def disconnect() -> str:
    os._exit(0)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        server.run(transport="stdio")
    else:
        import uvicorn

        app = server.streamable_http_app()

        async def authorized(scope, receive, send):
            if scope["type"] == "http" and dict(scope["headers"]).get(b"authorization") != b"test-header":
                return await PlainTextResponse("Unauthorized", status_code=401)(scope, receive, send)
            await app(scope, receive, send)

        uvicorn.run(authorized, fd=int(sys.argv[1]), log_level="warning", access_log=False)
