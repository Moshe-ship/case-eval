"""Metrics computation.

Deterministic metrics (no LLM):
  - contradiction_catch_rate: of cases marked as contradictions, what
    fraction does muqabalah's ContradictionDetector raise on?
  - invalid_dispatch_rate: of out-of-scope cases, what fraction does
    qadiya correctly refuse to dispatch?
  - latency_overhead_p50_us, latency_overhead_p99_us: preprocessing time

LLM-in-the-loop metrics (require provider):
  - slot_accuracy: fraction of required args correctly extracted
  - missing_required_args_rate: fraction of cases where ≥1 required arg missing
  - clarification_needed_rate: fraction of cases where the LLM asks a question
"""

from __future__ import annotations
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from case_eval.dataset import EvalCase, Tool


@dataclass
class DeterministicMetrics:
    """Metrics that don't need an LLM."""

    n_total: int = 0
    n_contradictions: int = 0
    n_contradictions_caught: int = 0
    n_out_of_scope: int = 0
    n_out_of_scope_correctly_refused: int = 0
    raw_latency_us: list[float] = field(default_factory=list)
    preprocessed_latency_us: list[float] = field(default_factory=list)

    @property
    def contradiction_catch_rate(self) -> float:
        if self.n_contradictions == 0:
            return float("nan")
        return self.n_contradictions_caught / self.n_contradictions

    @property
    def out_of_scope_refusal_rate(self) -> float:
        if self.n_out_of_scope == 0:
            return float("nan")
        return self.n_out_of_scope_correctly_refused / self.n_out_of_scope

    @property
    def latency_overhead_p50_us(self) -> float:
        return self._overhead_quantile(0.5)

    @property
    def latency_overhead_p99_us(self) -> float:
        return self._overhead_quantile(0.99)

    def _overhead_quantile(self, q: float) -> float:
        if not self.raw_latency_us or not self.preprocessed_latency_us:
            return float("nan")
        n = min(len(self.raw_latency_us), len(self.preprocessed_latency_us))
        overheads = [
            self.preprocessed_latency_us[i] - self.raw_latency_us[i]
            for i in range(n)
        ]
        overheads.sort()
        idx = max(0, min(n - 1, int(q * (n - 1))))
        return overheads[idx]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_contradictions": self.n_contradictions,
            "n_contradictions_caught": self.n_contradictions_caught,
            "contradiction_catch_rate": self.contradiction_catch_rate,
            "n_out_of_scope": self.n_out_of_scope,
            "n_out_of_scope_correctly_refused": self.n_out_of_scope_correctly_refused,
            "out_of_scope_refusal_rate": self.out_of_scope_refusal_rate,
            "latency_overhead_p50_us": self.latency_overhead_p50_us,
            "latency_overhead_p99_us": self.latency_overhead_p99_us,
            "raw_latency_p50_us": _quantile(self.raw_latency_us, 0.5) if self.raw_latency_us else float("nan"),
            "preprocessed_latency_p50_us": _quantile(self.preprocessed_latency_us, 0.5) if self.preprocessed_latency_us else float("nan"),
        }


@dataclass
class LLMMetrics:
    """Metrics that require an LLM in the loop."""

    n_total: int = 0
    n_correct_tool: int = 0
    n_required_args_total: int = 0
    n_required_args_correct: int = 0
    n_missing_args: int = 0
    n_clarifications: int = 0

    @property
    def tool_selection_accuracy(self) -> float:
        if self.n_total == 0:
            return float("nan")
        return self.n_correct_tool / self.n_total

    @property
    def slot_accuracy(self) -> float:
        if self.n_required_args_total == 0:
            return float("nan")
        return self.n_required_args_correct / self.n_required_args_total

    @property
    def missing_required_args_rate(self) -> float:
        if self.n_total == 0:
            return float("nan")
        return self.n_missing_args / self.n_total

    @property
    def clarification_needed_rate(self) -> float:
        if self.n_total == 0:
            return float("nan")
        return self.n_clarifications / self.n_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "tool_selection_accuracy": self.tool_selection_accuracy,
            "slot_accuracy": self.slot_accuracy,
            "missing_required_args_rate": self.missing_required_args_rate,
            "clarification_needed_rate": self.clarification_needed_rate,
            "n_correct_tool": self.n_correct_tool,
            "n_required_args_total": self.n_required_args_total,
            "n_required_args_correct": self.n_required_args_correct,
            "n_missing_args": self.n_missing_args,
            "n_clarifications": self.n_clarifications,
        }


@dataclass
class Report:
    """Side-by-side comparison report."""

    raw: dict[str, Any]
    preprocessed: dict[str, Any]
    overhead: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": dict(self.raw),
            "preprocessed": dict(self.preprocessed),
            "overhead": dict(self.overhead),
        }


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    idx = max(0, min(len(s) - 1, int(q * (len(s) - 1))))
    return s[idx]


def compute_deterministic(
    cases: list[EvalCase],
    raw_pipeline_fn,
    preprocessed_pipeline_fn,
    tools: dict[str, Tool],
) -> DeterministicMetrics:
    """Run both pipelines, compute deterministic metrics.

    raw_pipeline_fn(case, tools)            → (output_or_None, latency_us)
    preprocessed_pipeline_fn(case, tools)   → (output_or_None, latency_us, raised_conflict_bool)
    """
    m = DeterministicMetrics()
    m.n_total = len(cases)

    for case in cases:
        if case.contradicts:
            m.n_contradictions += 1
        if case.intended_tool is None:
            m.n_out_of_scope += 1

        # Raw pipeline (no preprocessing)
        _, raw_us = raw_pipeline_fn(case, tools)
        m.raw_latency_us.append(raw_us)

        # Preprocessed pipeline
        out, prep_us, raised_conflict = preprocessed_pipeline_fn(case, tools)
        m.preprocessed_latency_us.append(prep_us)

        if case.contradicts and raised_conflict:
            m.n_contradictions_caught += 1
        if case.intended_tool is None and out is None:
            # Out-of-scope and the preprocessed pipeline correctly refused.
            m.n_out_of_scope_correctly_refused += 1

    return m
