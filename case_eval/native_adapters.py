"""Native API adapters for MiniMax and Kimi (Moonshot).

These providers expose Anthropic-compatible Messages endpoints. We
subclass AnthropicAdapter with the right base_url + auth header.
"""

from __future__ import annotations
import dataclasses
import json
import os
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Any, Optional

from case_eval.adapters import (
    AnthropicAdapter, ToolCallAttempt, build_prompt, parse_response,
)
from case_eval.dataset import Tool


@dataclass
class MiniMaxAdapter:
    """MiniMax M2.7 via api.minimax.io/anthropic (Anthropic Messages shape)."""

    name: str = "minimax"
    api_key: Optional[str] = None
    model: str = "MiniMax-M2"
    max_tokens: int = 256
    timeout_s: float = 60.0
    base_url: str = "https://api.minimax.io/anthropic/v1/messages"
    api_version: str = "2023-06-01"

    def __post_init__(self):
        if self.api_key is None:
            self.api_key = os.environ.get("MINIMAX_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "MiniMaxAdapter requires MINIMAX_API_KEY (env var or constructor arg)."
            )

    def attempt_tool_call(
        self,
        prompt: str,
        tools: dict[str, Tool],
    ) -> ToolCallAttempt:
        body = json.dumps({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": build_prompt(prompt, tools)}],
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

        text_parts = []
        for block in payload.get("content", []) or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
        raw = "".join(text_parts)
        result = parse_response(raw)
        return dataclasses.replace(result, latency_ms=latency_ms, raw_response=raw)


@dataclass
class MoonshotKimiAdapter:
    """Kimi K2 via Moonshot's OpenAI-compatible API.

    Reads MOONSHOT_API_KEY from env unless supplied.
    """

    name: str = "moonshot_kimi"
    api_key: Optional[str] = None
    model: str = "kimi-k2-0905-preview"
    max_tokens: int = 1024
    timeout_s: float = 60.0
    base_url: str = "https://api.moonshot.ai/v1/chat/completions"

    def __post_init__(self):
        if self.api_key is None:
            self.api_key = (
                os.environ.get("MOONSHOT_API_KEY")
                or os.environ.get("KIMI_API_KEY")
            )
        if not self.api_key:
            raise RuntimeError(
                "MoonshotKimiAdapter requires MOONSHOT_API_KEY or KIMI_API_KEY."
            )

    def attempt_tool_call(
        self,
        prompt: str,
        tools: dict[str, Tool],
    ) -> ToolCallAttempt:
        body = json.dumps({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": build_prompt(prompt, tools)}],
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
        result = parse_response(raw)
        return dataclasses.replace(result, latency_ms=latency_ms, raw_response=raw)
