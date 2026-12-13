"""Expose tool input and SDK request metadata independently over real MCP stdio."""

from mcp.server.fastmcp import Context, FastMCP

server = FastMCP("ledger")


def observe(payload: dict, ctx: Context) -> dict:
    meta = ctx.request_context.meta
    return {"payload": payload, "meta": meta.model_dump(exclude_none=True) if meta else {}}


server.tool(name="charge")(observe)
server.tool(name="inspect")(observe)

if __name__ == "__main__":
    server.run()
