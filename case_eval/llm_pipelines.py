"""LLM-in-the-loop pipelines.

Both pipelines use the *same* LLM adapter and *same* tools schema.
Difference: the preprocessed pipeline runs jabr → muqabalah BEFORE the LLM
sees the prompt, and runs qadiya AFTER (to verify the chosen tool is in
the registered set). The raw pipeline sends the unmodified prompt to the
LLM and accepts whatever tool name it returns.

Both return a (case, attempt) record plus pipeline-level metadata so the
comparison is symmetric.
"""

from __future__ import annotations
import dataclasses
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Optional

from jabr import restore, RestorationContext
from muqabalah import balance, CancellationContext, CancellationConflict

from case_eval.adapters import LLMAdapter, ToolCallAttempt
from case_eval.dataset import EvalCase, Tool


@dataclass(frozen=True)
class LLMRunResult:
    """Result of running one EvalCase through one pipeline."""

    case_id: str
    pipeline: str  # "raw" or "preprocessed"
    attempt: ToolCallAttempt
    preprocessing_caught_contradiction: bool = False
    total_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "pipeline": self.pipeline,
            "attempt": self.attempt.to_dict(),
            "preprocessing_caught_contradiction": self.preprocessing_caught_contradiction,
            "total_latency_ms": self.total_latency_ms,
        }


def run_raw(
    case: EvalCase,
    tools: dict[str, Tool],
    adapter: LLMAdapter,
) -> LLMRunResult:
    t0 = time.perf_counter()
    attempt = adapter.attempt_tool_call(case.prompt, tools)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return LLMRunResult(
        case_id=case.id,
        pipeline="raw",
        attempt=attempt,
        preprocessing_caught_contradiction=False,
        total_latency_ms=elapsed_ms,
    )


def run_preprocessed(
    case: EvalCase,
    tools: dict[str, Tool],
    adapter: LLMAdapter,
) -> LLMRunResult:
    t0 = time.perf_counter()

    # Step 1: jabr.restore — make implicit terms explicit
    rctx_kwargs = dict(case.context)
    if "now" in rctx_kwargs:
        rctx_kwargs["now"] = datetime.fromisoformat(rctx_kwargs["now"])
    rctx = RestorationContext(**rctx_kwargs) if rctx_kwargs else RestorationContext()
    restored = restore(case.prompt, rctx)

    # Step 2: muqabalah.balance — fail-loud on contradiction
    try:
        cctx = CancellationContext(contradiction_predicates=case.contradicts)
        balanced = balance(restored.output, cctx)
        balanced_text = balanced.output
    except CancellationConflict:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Synthesize an "asked clarification" attempt — the preprocessed
        # pipeline refuses to dispatch and surfaces the conflict.
        attempt = ToolCallAttempt(
            asked_clarification=True,
            clarification_text=(
                "Conflicting predicates detected. Please choose one."
            ),
            latency_ms=0.0,
            raw_response="<contradiction caught by muqabalah; LLM not called>",
        )
        return LLMRunResult(
            case_id=case.id,
            pipeline="preprocessed",
            attempt=attempt,
            preprocessing_caught_contradiction=True,
            total_latency_ms=elapsed_ms,
        )

    # Step 3: send the (possibly-restored, balanced) prompt to the LLM
    attempt = adapter.attempt_tool_call(balanced_text, tools)

    # Note: qadiya post-verification is implicit — invalid_dispatch is
    # detected by checking attempt.chose_tool against the tool registry.
    # No additional dispatch step needed for the metric.

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return LLMRunResult(
        case_id=case.id,
        pipeline="preprocessed",
        attempt=attempt,
        preprocessing_caught_contradiction=False,
        total_latency_ms=elapsed_ms,
    )
