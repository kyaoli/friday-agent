"""OpenAI-compatible Chat Completions transport and streaming attempt assembly."""

from collections.abc import AsyncIterator
from datetime import datetime, timezone
import asyncio
import json
from contextlib import aclosing
import re
from time import monotonic
from typing import Any, Protocol

import httpx
import openai


class Provider(Protocol):
    model: str

    def stream(self, request: dict) -> AsyncIterator[dict]: ...


class OpenAIProvider:
    def __init__(self, *, api_key: str, base_url: str, model: str, timeout: float = 90.0):
        self.model = model
        self._client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0
        )

    async def stream(self, request: dict) -> AsyncIterator[dict]:
        response = await self._client.chat.completions.create(**request)
        async with response:
            async for chunk in response:
                yield chunk.model_dump(mode="json", exclude_unset=True)

    def direct_answer_options(self) -> dict:
        """Reserve the output budget for visible text on the native DeepSeek endpoint."""
        if self._client.base_url.host == "api.deepseek.com":
            return {"extra_body": {"thinking": {"type": "disabled"}}}
        return {}

    async def close(self) -> None:
        await self._client.close()


class StreamFailure(Exception):
    def __init__(self, kind: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable


def _context_overflow(body) -> bool:
    if not isinstance(body, dict):
        return False
    error = body.get("error", body)
    if not isinstance(error, dict):
        return False
    codes = {"prompt_too_long", "context_length_exceeded", "context_window_exceeded"}
    if any(isinstance(error.get(k), str) and error[k].lower() in codes for k in ("type", "code")):
        return True
    message = error.get("message")
    return isinstance(message, str) and bool(re.search(
        r"\b(?:prompt (?:is )?too long|maximum context length|exceeds? (?:the )?context (?:length|window))\b",
        message, flags=re.I,
    ))


def classify_error(exc: Exception) -> dict:
    """Store categories only. SDK exception messages can include headers or request bodies."""
    if isinstance(exc, StreamFailure):
        return {"kind": exc.kind, "message": str(exc), "retryable": exc.retryable}
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        if status in {400, 413, 422} and _context_overflow(exc.body):
            return {"kind": "context_length_exceeded", "message": "Provider rejected the prompt length.",
                    "http_status": status, "retryable": False}
        kind = {
            400: "invalid_request", 401: "authentication", 403: "permission",
            404: "not_found", 408: "timeout", 409: "conflict", 429: "rate_limit",
        }.get(status, "server_error" if status >= 500 else "http_error")
        return {
            "kind": kind, "message": f"Provider returned HTTP {status}.",
            "http_status": status, "retryable": status in (408, 409, 429) or status >= 500,
        }
    if isinstance(exc, openai.APIError) and _context_overflow(exc.body):
        # The SDK raises APIError for error frames in an HTTP 200 SSE stream.
        return {"kind": "context_length_exceeded", "message": "Provider rejected the prompt length.",
                "retryable": False}
    if isinstance(exc, (TimeoutError, openai.APITimeoutError, httpx.TimeoutException)):
        return {"kind": "timeout", "message": "Provider response timed out.", "retryable": True}
    if isinstance(exc, (openai.APIConnectionError, httpx.TransportError, ConnectionError)):
        return {"kind": "connection", "message": "Provider connection interrupted.", "retryable": True}
    return {"kind": "provider_error", "message": "Unable to process provider stream.", "retryable": False}


def _usage(raw: dict) -> dict:
    result = {
        key: raw[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(raw.get(key), int)
    }
    details = raw.get("prompt_tokens_details") or {}
    cached = raw.get("prompt_cache_hit_tokens", details.get("cached_tokens"))
    if isinstance(cached, int):
        result["cached_tokens"] = cached
    if isinstance(raw.get("prompt_cache_miss_tokens"), int):
        result["cache_miss_tokens"] = raw["prompt_cache_miss_tokens"]
    reasoning = (raw.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if isinstance(reasoning, int):
        result["reasoning_tokens"] = reasoning
    return result


class Attempt:
    """Accumulate one response. Only a complete, validated message enters model history."""

    def __init__(self):
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.started = monotonic()
        self.first: float | None = None
        self.last: float | None = None
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, dict[str, Any]] = {}
        self.stream: list[dict] = []
        self.usage: dict = {}
        self.finish_reason: str | None = None

    def accept(self, chunk: dict) -> str:
        now = monotonic()
        if chunk.get("error"):
            if _context_overflow(chunk):
                raise StreamFailure("context_length_exceeded", "Provider rejected the prompt length.")
            raise StreamFailure("upstream_error", "Provider reported a stream error.")
        self.stream.append({"offset_ms": round((now - self.started) * 1000, 3), "chunk": chunk})
        if chunk.get("usage") is not None:
            self.usage = _usage(chunk["usage"])
        if not chunk.get("choices"):  # Includes the final usage-only chunk.
            return ""
        choice = chunk["choices"][0]
        if choice.get("finish_reason"):
            self.finish_reason = choice["finish_reason"]
        delta = choice.get("delta") or {}
        if delta.get("refusal"):
            raise StreamFailure("refusal", "Provider declined the request.")
        text = delta.get("content") or ""
        reasoning = delta.get("reasoning_content") or ""
        fragments = delta.get("tool_calls") or []
        received = bool(text or reasoning)
        if text:
            self.content.append(text)
        if reasoning:
            self.reasoning.append(reasoning)
        for part in fragments:
            index = part.get("index")
            if not isinstance(index, int) or index < 0:
                raise StreamFailure("invalid_tool_call", "Tool-call index is missing or invalid.")
            call = self.calls.setdefault(index, {
                "id": "", "type": "function", "function": {"name": "", "arguments": ""}
            })
            function = part.get("function") or {}
            call["id"] += part.get("id") or ""
            call["function"]["name"] += function.get("name") or ""
            call["function"]["arguments"] += function.get("arguments") or ""
            received |= bool(part.get("id") or function.get("name") or function.get("arguments"))
        if received:
            if self.first is None:
                self.first = now
            self.last = now
        return text

    def message(self) -> dict:
        result: dict = {"role": "assistant", "content": "".join(self.content) or None}
        if self.reasoning:
            result["reasoning_content"] = "".join(self.reasoning)
        if self.calls:
            result["tool_calls"] = [self.calls[i] for i in sorted(self.calls)]
        return result

    def finish(self) -> dict:
        if self.finish_reason is None:
            raise StreamFailure("incomplete_stream", "Stream ended before its finish marker.", True)
        if self.finish_reason not in ("stop", "tool_calls"):
            kind = self.finish_reason if self.finish_reason in ("length", "content_filter") else "unsupported_finish"
            raise StreamFailure(kind, "Provider ended generation without a complete reply.")
        if self.calls:
            ids = [call["id"] for call in self.calls.values()]
            if (not all(ids) or len(set(ids)) != len(ids)
                    or not all(call["function"]["name"] for call in self.calls.values())):
                raise StreamFailure("invalid_tool_call", "Tool calls require distinct IDs and names.")
        elif self.finish_reason == "tool_calls" or not self.content:
            raise StreamFailure("empty_response", "Provider returned no usable assistant reply.")
        return self.message()

    def details(self, number: int) -> dict:
        first, last = self.first, self.last
        timing = {
            "started_at": self.started_at,
            "llm_ms": round((monotonic() - self.started) * 1000, 3),
            "ttft_ms": round((first - self.started) * 1000, 3) if first is not None else None,
            "decode_ms": round((last - first) * 1000, 3) if last is not None and first is not None else None,
        }
        return {"attempt": number, "timing": timing, "usage": self.usage, "stream": self.stream}


async def complete_json(provider, system: str, state: dict, *, max_tokens=4096, attempts=3) -> dict:
    request = {
        "model": provider.model, "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": json.dumps(state, ensure_ascii=False, allow_nan=False)}],
        "stream": True, "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
    }
    if hasattr(provider, "direct_answer_options"):
        request.update(provider.direct_answer_options())
    for attempt_number in range(1, attempts + 1):
        attempt = Attempt()
        try:
            async with asyncio.timeout(45), aclosing(provider.stream(request)) as chunks:
                async for chunk in chunks:
                    attempt.accept(chunk)
            message = attempt.finish()
        except Exception as exc:
            if isinstance(exc, StreamFailure) and exc.kind == "length":
                raise
            if attempt_number == attempts or not classify_error(exc)["retryable"]:
                raise
            await asyncio.sleep(0.25 * 2 ** (attempt_number - 1))
            continue
        if message.get("tool_calls"):
            raise ValueError("Unexpected tool call in structured response.")
        body = json.loads(message["content"])
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object.")
        return body
