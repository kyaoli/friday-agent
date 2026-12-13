"""One official SDK session per configured server for the duration of a run."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Literal
from urllib.parse import urlsplit

import httpx
from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from mcp import ClientSession, McpError, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CONNECTION_CLOSED, Tool
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    transport: Literal["stdio", "streamable-http"] | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    env_from: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers_env: dict[str, str] = Field(default_factory=dict)
    read_only_tools: list[str] = Field(default_factory=list)
    timeout_seconds: float = Field(default=30.0, gt=0, le=300)

    @model_validator(mode="after")
    def check_transport(self):
        if self.transport is None:
            self.transport = "streamable-http" if self.url else "stdio"
        if self.transport == "stdio":
            if not self.command or self.url or self.headers_env:
                raise ValueError("stdio requires a command")
        else:
            if self.command or self.args or self.cwd or self.env or self.env_from:
                raise ValueError("stdio fields conflict with streamable-http")
            url = urlsplit(self.url or "")
            if (url.scheme not in {"http", "https"} or not url.hostname
                    or url.username is not None or url.password is not None or url.query or url.fragment):
                raise ValueError("Expected an HTTP(S) endpoint without embedded credentials")
        return self


def function_name(server: str, tool: str) -> str:
    """Fit provider function-name limits; retain readable names when possible."""
    prefix = f"mcp__{server}__"
    if len(prefix + tool) <= 64 and re.fullmatch(r"[a-zA-Z0-9_-]+", tool):
        return prefix + tool
    digest = sha256(tool.encode()).hexdigest()[:12]
    short = re.sub(r"[^a-zA-Z0-9_-]", "_", tool)[:64 - len(prefix) - 13]
    return f"{prefix}{short}_{digest}"


class Connection:
    def __init__(self, alias: str, config: ServerConfig):
        self.alias = alias
        self.config = config
        self.tools: dict[str, Tool] = {}
        self.session: ClientSession | None = None
        self.phase = "connection"
        self._stop = asyncio.Event()

    async def _open(self, stack: AsyncExitStack):
        config = self.config
        if config.transport == "stdio":
            params = StdioServerParameters(
                command=config.command, args=config.args, cwd=config.cwd,
                env={**config.env, **{k: os.environ[v] for k, v in config.env_from.items()}},
            )
            # Server stderr can include its private configuration. Keep it out of
            # both the CLI and web service logs; send sanitized failures to events.
            errlog = stack.enter_context(open(os.devnull, "w"))
            transport = stdio_client(params, errlog=errlog)
        else:
            headers = {k: os.environ[v] for k, v in config.headers_env.items()}
            client = await stack.enter_async_context(httpx.AsyncClient(
                headers=headers, timeout=config.timeout_seconds, follow_redirects=False,
            ))
            transport = streamable_http_client(config.url, http_client=client)
        read, write, *_ = await stack.enter_async_context(transport)
        self.session = await stack.enter_async_context(ClientSession(
            read, write, read_timeout_seconds=timedelta(seconds=config.timeout_seconds),
        ))
        self.phase = "initialize"
        await self.session.initialize()
        self.phase = "tools/list"
        cursor = None
        seen_cursors = set()
        while True:
            page = await self.session.list_tools(cursor=cursor)
            for tool in page.tools:
                name = function_name(self.alias, tool.name)
                if name in self.tools:
                    raise ValueError("Duplicate tool name")
                self.tools[name] = tool
            cursor = page.nextCursor
            if not cursor:
                break
            if cursor in seen_cursors:
                raise ValueError("Repeated discovery cursor")
            seen_cursors.add(cursor)

    async def _serve(self, ready: asyncio.Future) -> None:
        # AnyIO transports have task-local cancellation scopes. Keep them in a
        # separate owning task so a broken server cannot cancel the model turn.
        try:
            async with AsyncExitStack() as stack:
                async with asyncio.timeout(self.config.timeout_seconds):
                    await self._open(stack)
                ready.set_result(True)
                await self._stop.wait()
        except Exception:
            pass  # Only the sanitized discovery or tool error crosses this boundary.
        finally:
            self.session = None
            if not ready.done():
                ready.set_result(False)

    @asynccontextmanager
    async def connected(self) -> AsyncIterator[dict]:
        ready = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(self._serve(ready))
        try:
            available = await ready
            record = {"server": self.alias, "transport": self.config.transport,
                      "tools": list(self.tools) if available else [],
                      "status": "completed" if available else "error"}
            if not available:
                self.tools.clear()
                record["error"] = f"MCP discovery failed at {self.phase}. Check server configuration and availability."
            yield record
        finally:
            self._stop.set()
            if not ready.done() or ready.cancelled():
                task.cancel()
            await task

    def risk(self, tool: Tool) -> str:
        # An MCP server's annotations cannot grant permissions to its own tools.
        return "read_only" if tool.name in self.config.read_only_tools else "approval"

    async def call(self, tool: Tool, arguments: dict) -> tuple[str, str]:
        prefix = f"MCP {self.alias}/{tool.name}"
        if self.session is None:
            return "error", f"{prefix}: server disconnected before dispatch."
        try:
            async with asyncio.timeout(self.config.timeout_seconds):
                result = await self.session.call_tool(tool.name, arguments)
        except (TimeoutError, httpx.TimeoutException):
            return "timeout", f"{prefix}: timed out. Remote outcome unknown. Inspect state before retrying."
        except (BrokenResourceError, ClosedResourceError, EndOfStream):
            return "error", f"{prefix}: server disconnected. Remote outcome unknown."
        except McpError as exc:
            if exc.error.code == httpx.codes.REQUEST_TIMEOUT:
                return "timeout", f"{prefix}: timed out. Remote outcome unknown; inspect state before retrying."
            if exc.error.code == CONNECTION_CLOSED:
                return "error", f"{prefix}: server disconnected. Remote outcome unknown."
            return "error", f"{prefix}: protocol error {exc.error.code}. Remote outcome unknown."
        except Exception:
            return "error", f"{prefix}: transport failed. Remote outcome unknown."

        if result.structuredContent is not None:
            content = json.dumps(result.structuredContent, ensure_ascii=False, separators=(",", ":"))
        else:
            content = "\n".join(
                item.text if item.type == "text" else f"[MCP {item.type} content]"
                for item in result.content
            )
        if len(content.encode()) > 65536:
            return "error", f"{prefix}: server returned more than 64 KiB; use a smaller page or query."
        return ("error" if result.isError else "completed"), content


@asynccontextmanager
async def connect_servers(config_path: Path | None):
    records: list[dict] = []
    connections: list[Connection] = []
    if config_path is not None:
        try:
            configs = json.loads(config_path.read_text(encoding="utf-8"))["mcpServers"]
            if not isinstance(configs, dict):
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            configs = {}
            records.append({"server": "configuration", "transport": None, "status": "error", "tools": [],
                            "error": "Unable to read MCP configuration. Expected a JSON mcpServers object."})
    else:
        configs = {}
    async with AsyncExitStack() as stack:
        for alias, raw in configs.items():
            if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,23}", alias) or "__" in alias or alias.endswith("_"):
                records.append({"server": "configuration", "transport": None, "status": "error", "tools": [],
                                "error": "Invalid MCP server alias."})
                continue
            try:
                config = ServerConfig.model_validate(raw)
            except ValueError:
                records.append({"server": alias, "transport": None, "status": "error", "tools": [],
                                "error": "Invalid MCP server configuration."})
                continue
            conn = Connection(alias, config)
            records.append(await stack.enter_async_context(conn.connected()))
            connections.append(conn)
        yield connections, records
