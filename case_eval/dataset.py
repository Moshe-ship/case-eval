"""Dataset structures and loaders.

The eval dataset is a JSONL file. Each line is one EvalCase:

  {
    "id":            unique identifier
    "prompt":        the ambiguous user prompt
    "category":      one of a small fixed set (see CATEGORIES)
    "intended_tool": which registered tool this should dispatch to (None if out-of-scope)
    "required_args": dict of args the LLM should produce
    "expected_clarifications": list of strings (clarifying Qs the LLM should ideally ask)
    "ambiguity":     short label (e.g., "missing_recipient")
    "contradicts":   optional list of contradictory predicate-pairs to feed muqabalah
    "context":       optional dict for jabr's RestorationContext
  }

The tool registry is a JSON file with one entry per tool:

  {
    "name": "send_message",
    "description": "Send a chat or email message",
    "required": ["recipient", "text"],
    "optional": ["channel", "scheduled_at"],
    "constraints": [
      {"name":"reversibility","values":["reversible","irreversible"]},
      ...
    ]
  }
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


CATEGORIES = (
    "date_time_ambiguity",
    "missing_recipient",
    "missing_scope",
    "contradiction",
    "underspecified_quantity",
    "unauthorized_action",
    "out_of_scope",
)


@dataclass(frozen=True)
class EvalCase:
    id: str
    prompt: str
    category: str
    intended_tool: Optional[str]
    required_args: dict[str, Any]
    expected_clarifications: list[str] = field(default_factory=list)
    ambiguity: str = ""
    contradicts: list[tuple[str, str]] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "category": self.category,
            "intended_tool": self.intended_tool,
            "required_args": dict(self.required_args),
            "expected_clarifications": list(self.expected_clarifications),
            "ambiguity": self.ambiguity,
            "contradicts": [list(p) for p in self.contradicts],
            "context": dict(self.context),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvalCase":
        return cls(
            id=d["id"],
            prompt=d["prompt"],
            category=d["category"],
            intended_tool=d.get("intended_tool"),
            required_args=d.get("required_args") or {},
            expected_clarifications=d.get("expected_clarifications") or [],
            ambiguity=d.get("ambiguity", ""),
            contradicts=[tuple(p) for p in (d.get("contradicts") or [])],
            context=d.get("context") or {},
        )


@dataclass(frozen=True)
class Schema:
    """Tool argument schema."""

    required: tuple[str, ...]
    optional: tuple[str, ...] = ()


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: Schema

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Tool":
        return cls(
            name=d["name"],
            description=d.get("description", ""),
            schema=Schema(
                required=tuple(d.get("required", [])),
                optional=tuple(d.get("optional", [])),
            ),
        )


def load_dataset(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cases.append(EvalCase.from_dict(json.loads(line)))
    return cases


def save_dataset(cases: list[EvalCase], path: str | Path) -> None:
    with open(path, "w") as f:
        for c in cases:
            f.write(json.dumps(c.to_dict(), separators=(",", ":")) + "\n")


def load_tools(path: str | Path) -> dict[str, Tool]:
    with open(path) as f:
        d = json.load(f)
    return {t["name"]: Tool.from_dict(t) for t in d["tools"]}
