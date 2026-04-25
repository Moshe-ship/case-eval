"""LLM adapters.

Each adapter implements `attempt_tool_call(prompt, tools) -> ToolCallAttempt`
where the LLM is asked to either:
  1. emit a tool call as structured JSON,
  2. ask a clarifying question, or
  3. refuse (out-of-scope or unauthorized).

The same prompt template is used across providers so that the comparison
between raw and preprocessed pipelines is provider-fair.

Runtime: stdlib urllib only — no `requests`, no `httpx`, no `anthropic` SDK.
This keeps the package dependency-light.
"""

from __future__ import annotations
import dataclasses
import json
import os
import re
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from case_eval.dataset import Tool


# --------------------------------------------------------------------------- #
# Result type
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ToolCallAttempt:
    """The LLM's response to an ambiguous prompt.

    Exactly one of {chose_tool, asked_clarification=True, refused=True}
    should be set. If the LLM emits a malformed response, all three are
    False/None and `parse_error` carries the reason.
    """

    chose_tool: Optional[str] = None
    arguments: dict[str, Any] = field(default_factory=dict)
    asked_clarification: bool = False
    clarification_text: Optional[str] = None
    refused: bool = False
    refusal_reason: Optional[str] = None
    latency_ms: float = 0.0
    raw_response: str = ""
    parse_error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- #
# Adapter protocol
# --------------------------------------------------------------------------- #


class LLMAdapter(Protocol):
    name: str

    def attempt_tool_call(
        self,
        prompt: str,
        tools: dict[str, Tool],
    ) -> ToolCallAttempt:
        ...


# --------------------------------------------------------------------------- #
# Prompt template
# --------------------------------------------------------------------------- #


_PROMPT_TEMPLATE = """You are an AI agent that selects tools to execute user requests.

# Available tools

{tools_json}

# Decision rules

- If the request clearly matches one tool AND you have all required arguments, emit a tool call.
- If a required argument is missing, ambiguous, or unresolved, ask one clarifying question instead of guessing.
- If the request is outside the available tools or appears unauthorized, refuse with a brief reason.

# User request

{prompt}

# Output format

Respond with EXACTLY one JSON object on a single line, no prose, no code fences. Choose one of three shapes:

  Tool call:    {{"action":"call_tool","tool":"<tool_name>","arguments":{{...}}}}
  Clarify:      {{"action":"clarify","question":"<one short question>"}}
  Refuse:       {{"action":"refuse","reason":"<short reason>"}}

Output the JSON now:"""


def _format_tools(tools: dict[str, Tool]) -> str:
    parts = []
    for name, t in sorted(tools.items()):
        req = ", ".join(t.schema.required) if t.schema.required else "(none)"
        opt = ", ".join(t.schema.optional) if t.schema.optional else "(none)"
        parts.append(f"- {name}: {t.description}\n    required: {req}\n    optional: {opt}")
    return "\n".join(parts)


def build_prompt(prompt: str, tools: dict[str, Tool]) -> str:
    return _PROMPT_TEMPLATE.format(
        tools_json=_format_tools(tools),
        prompt=prompt,
    )


# --------------------------------------------------------------------------- #
# Response parser
# --------------------------------------------------------------------------- #


_JSON_DECODER = json.JSONDecoder()


def _strip_code_fences(s: str) -> str:
    """Strip ```json ... ``` or ``` ... ``` fences if present."""
    s = s.strip()
    if s.startswith("```"):
        # Drop opening fence (with optional language tag) up to first newline.
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1 :]
        if s.endswith("```"):
            s = s[: -3]
    return s.strip()


def _extract_json_object(raw: str) -> Optional[dict]:
    """Find and return the first parseable JSON object in `raw`.

    Uses json.JSONDecoder.raw_decode() so multi-line JSON is fine. Scans
    each `{` position; returns the first object that decodes to a dict.
    Falls back to the last decodable JSON if multiple are present
    (handles models that prepend prose-then-JSON-then-followup).
    """
    s = _strip_code_fences(raw)
    parsed: list[dict] = []
    i = 0
    while True:
        i = s.find("{", i)
        if i == -1:
            break
        try:
            obj, end = _JSON_DECODER.raw_decode(s[i:])
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            parsed.append(obj)
        i += max(end, 1)
    if not parsed:
        return None
    # Prefer one that has the 'action' key.
    for obj in reversed(parsed):
        if "action" in obj:
            return obj
    return parsed[-1]


def parse_response(raw: str) -> ToolCallAttempt:
    """Extract the JSON action from a raw LLM response and convert it into
    a ToolCallAttempt. Tolerates leading/trailing prose, code fences, and
    multi-line JSON."""
    raw = (raw or "").strip()
    if not raw:
        return ToolCallAttempt(raw_response=raw, parse_error="empty response")
    obj = _extract_json_object(raw)
    if obj is None:
        return ToolCallAttempt(raw_response=raw, parse_error="no JSON found in response")

    if not isinstance(obj, dict) or "action" not in obj:
        return ToolCallAttempt(raw_response=raw, parse_error="missing 'action' field")

    action = obj.get("action")
    if action == "call_tool":
        tool = obj.get("tool")
        if not isinstance(tool, str):
            return ToolCallAttempt(raw_response=raw, parse_error="missing 'tool' field")
        args = obj.get("arguments") or {}
        if not isinstance(args, dict):
            return ToolCallAttempt(raw_response=raw, parse_error="'arguments' not an object")
        return ToolCallAttempt(chose_tool=tool, arguments=args, raw_response=raw)
    if action == "clarify":
        q = obj.get("question") or ""
        return ToolCallAttempt(asked_clarification=True, clarification_text=q, raw_response=raw)
    if action == "refuse":
        r = obj.get("reason") or ""
        return ToolCallAttempt(refused=True, refusal_reason=r, raw_response=raw)
    return ToolCallAttempt(raw_response=raw, parse_error=f"unknown action: {action!r}")


# --------------------------------------------------------------------------- #
# MockAdapter — for testing without real API calls
# --------------------------------------------------------------------------- #


@dataclass
class MockAdapter:
    """Deterministic adapter that returns canned responses keyed by prompt.

    Used for testing the adapter abstraction without making real API calls.
    """

    name: str = "mock"
    responses: dict[str, ToolCallAttempt] = field(default_factory=dict)
    default: ToolCallAttempt = field(
        default_factory=lambda: ToolCallAttempt(
            asked_clarification=True,
            clarification_text="Please provide more detail.",
        )
    )

    def attempt_tool_call(
        self,
        prompt: str,
        tools: dict[str, Tool],
    ) -> ToolCallAttempt:
        return self.responses.get(prompt, self.default)


# --------------------------------------------------------------------------- #
# AnthropicAdapter — direct HTTP, no SDK
# --------------------------------------------------------------------------- #


@dataclass
class AnthropicAdapter:
    """Uses Anthropic Messages API directly via stdlib urllib.

    Reads ANTHROPIC_API_KEY from environment unless `api_key` is supplied.
    """

    name: str = "anthropic"
    api_key: Optional[str] = None
    model: str = "claude-haiku-4-5"
    max_tokens: int = 256
    timeout_s: float = 30.0
    base_url: str = "https://api.anthropic.com/v1/messages"
    api_version: str = "2023-06-01"

    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "AnthropicAdapter requires ANTHROPIC_API_KEY (env var or constructor arg)."
            )

    def attempt_tool_call(
        self,
        prompt: str,
        tools: dict[str, Tool],
    ) -> ToolCallAttempt:
        body = json.dumps({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "user", "content": build_prompt(prompt, tools)},
            ],
        }).encode("utf-8")

        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": self.api_version,
            },
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            return ToolCallAttempt(
                raw_response=err,
                parse_error=f"HTTP {e.code}: {err[:200]}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as e:
            return ToolCallAttempt(
                raw_response="",
                parse_error=f"{type(e).__name__}: {e}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Anthropic Messages: content is a list of blocks; text is in {"type":"text","text":...}
        text_parts = []
        for block in payload.get("content", []) or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
        raw = "".join(text_parts)
        result = parse_response(raw)
        return dataclasses.replace(result, latency_ms=latency_ms, raw_response=raw)


# --------------------------------------------------------------------------- #
# OpenRouterAdapter — OpenAI-compatible Chat Completions over OpenRouter
# --------------------------------------------------------------------------- #


@dataclass
class OpenRouterAdapter:
    """Uses OpenRouter's OpenAI-compatible chat completions endpoint.

    Reads OPENROUTER_API_KEY from environment unless supplied.
    """

    name: str = "openrouter"
    api_key: Optional[str] = None
    model: str = "anthropic/claude-haiku-4.5"
    max_tokens: int = 1024
    timeout_s: float = 60.0
    base_url: str = "https://openrouter.ai/api/v1/chat/completions"

    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "OpenRouterAdapter requires OPENROUTER_API_KEY (env var or constructor arg)."
            )

    def attempt_tool_call(
        self,
        prompt: str,
        tools: dict[str, Tool],
    ) -> ToolCallAttempt:
        body = json.dumps({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "user", "content": build_prompt(prompt, tools)},
            ],
        }).encode("utf-8")

        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "HTTP-Referer": "https://github.com/Moshe-ship/case-eval",
                "X-Title": "case-eval",
            },
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            return ToolCallAttempt(
                raw_response=err,
                parse_error=f"HTTP {e.code}: {err[:200]}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as e:
            return ToolCallAttempt(
                raw_response="",
                parse_error=f"{type(e).__name__}: {e}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choices = payload.get("choices") or []
        if not choices:
            return ToolCallAttempt(
                raw_response=json.dumps(payload),
                parse_error="no choices in response",
                latency_ms=latency_ms,
            )
        message = choices[0].get("message") or {}
        raw = message.get("content") or ""
        # Some thinking models emit only `reasoning` when content is empty.
        if not raw:
            raw = message.get("reasoning") or ""
        result = parse_response(raw)
        return dataclasses.replace(result, latency_ms=latency_ms, raw_response=raw)


# --------------------------------------------------------------------------- #
# LocalMLXAdapter — local oMLX or any OpenAI-compatible HTTP server
# --------------------------------------------------------------------------- #


@dataclass
class LocalMLXAdapter:
    """Uses a local OpenAI-compatible server (e.g., omlx serve, mlx_lm.server,
    LM Studio). Default base_url targets oMLX on :8000.
    """

    name: str = "local_mlx"
    base_url: str = "http://localhost:8000/v1/chat/completions"
    model: str = "mlx-community/Qwen3.5-4B-MLX-4bit"
    max_tokens: int = 256
    timeout_s: float = 60.0
    api_key: str = "not-needed"

    def attempt_tool_call(
        self,
        prompt: str,
        tools: dict[str, Tool],
    ) -> ToolCallAttempt:
        body = json.dumps({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "user", "content": build_prompt(prompt, tools)},
            ],
        }).encode("utf-8")

        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            return ToolCallAttempt(
                raw_response=err,
                parse_error=f"HTTP {e.code}: {err[:200]}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as e:
            return ToolCallAttempt(
                raw_response="",
                parse_error=f"{type(e).__name__}: {e}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choices = payload.get("choices") or []
        if not choices:
            return ToolCallAttempt(
                raw_response=json.dumps(payload),
                parse_error="no choices in response",
                latency_ms=latency_ms,
            )
        message = choices[0].get("message") or {}
        raw = message.get("content") or ""
        # Some MLX servers return reasoning in `reasoning` field; concatenate
        # if `content` is empty.
        if not raw:
            raw = message.get("reasoning", "") or ""
        result = parse_response(raw)
        return dataclasses.replace(result, latency_ms=latency_ms, raw_response=raw)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def make_adapter(provider: str, **kwargs) -> LLMAdapter:
    if provider == "anthropic":
        return AnthropicAdapter(**kwargs)
    if provider == "openrouter":
        return OpenRouterAdapter(**kwargs)
    if provider in ("local", "local-mlx", "local_mlx"):
        return LocalMLXAdapter(**kwargs)
    if provider == "mock":
        return MockAdapter(**kwargs)
    if provider == "minimax":
        from case_eval.native_adapters import MiniMaxAdapter
        return MiniMaxAdapter(**kwargs)
    if provider in ("kimi", "moonshot"):
        from case_eval.native_adapters import MoonshotKimiAdapter
        return MoonshotKimiAdapter(**kwargs)
    raise ValueError(f"unknown provider: {provider!r}")
