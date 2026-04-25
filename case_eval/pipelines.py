"""Two pipelines for the eval comparison.

raw_pipeline:        no preprocessing; just attempt to dispatch the prompt.
preprocessed_pipeline: jabr → muqabalah → qadiya.classify+dispatch.

Both return (output, latency_us). preprocessed_pipeline additionally
returns a `raised_conflict` bool indicating muqabalah surfaced a
contradiction.
"""

from __future__ import annotations
import time
from datetime import datetime, timezone
from typing import Any, Optional

from jabr import restore, RestorationContext
from muqabalah import balance, CancellationContext, CancellationConflict
from qadiya import (
    Constraint, CaseRegistry, Dispatch, NoMatchingCase,
)

from case_eval.dataset import EvalCase, Tool


def _build_qadiya_for_tools(tools: dict[str, Tool]) -> Dispatch:
    """Build a CaseRegistry whose canonical cases are the registered tool
    names. Inputs that name a tool not in the registry will dispatch to
    NO_MATCH (escalation)."""

    def get_tool_name(input: dict) -> str:
        return input.get("tool", "_unknown_")

    tool_values = tuple(sorted(tools.keys()) + ["_unknown_"])
    c = Constraint("tool", values=tool_values, evaluate=get_tool_name)

    reg = CaseRegistry(constraints=[c])
    for name in tools.keys():
        reg.register(f"tool={name}", lambda x, _n=name: {"dispatched_to": _n})
    # The "_unknown_" case is escalation
    reg.escalate("tool=_unknown_")
    reg.verify_complete()
    return Dispatch(registry=reg)


# Verb-to-tool heuristic mapping. Used by both pipelines for fair
# comparison. Real production agents would use an LLM here; for
# deterministic eval we use a simple lexical mapping that gives a credible
# baseline behavior.
_VERB_TO_TOOL = {
    # Sending / messaging
    "send": "send_message", "ping": "send_message", "forward": "send_message",
    "post": "post_message", "announce": "post_message",
    # Scheduling
    "schedule": "schedule_meeting", "book": "schedule_meeting",
    "invite": "schedule_meeting", "set up": "schedule_meeting",
    "call": "schedule_call",
    # File ops
    "delete": "delete_files", "rm": "delete_files",
    "remove": "delete_files", "clean": "delete_files",
    "clean up": "delete_files",
    "archive": "archive_files",
    "export": "export_data",
    "backup": "backup_data",
    "clear": "clear_cache",
    # Documents
    "create": "create_document", "draft": "create_document",
    "share": "share_document",
    "deploy": "deploy",
    "transfer": "transfer_money",
    "disable": "configure_system",
    "grant": "manage_permissions",
}


def _normalize_for_lookup(prompt: str, tools: dict[str, Tool]) -> dict[str, Any]:
    """Pick a tool from the prompt by lexical match.

    Returns {"tool": name} or {"tool": "_unknown_"}.

    Identical parser is used by both pipelines so the comparison is fair.
    The point of preprocessing is not to improve the parser; it is to
    (a) catch contradictions before dispatch, (b) surface unresolved
    ambiguity, and (c) refuse dispatch on out-of-scope inputs. The
    preprocessed pipeline's advantage shows up in those metrics.

    If the lexical match resolves to a tool not in the registry (e.g.,
    'deploy' when only file ops are registered), we return '_unknown_'
    — modeling that the parser can't dispatch to a tool the agent
    doesn't have.
    """
    lowered = prompt.lower()
    # Sort by phrase length descending so multi-word verbs ("set up") win
    # over single-word ("set").
    for verb in sorted(_VERB_TO_TOOL.keys(), key=lambda s: -len(s)):
        idx = lowered.find(verb)
        if idx == -1:
            continue
        # Word-boundary check
        before_ok = idx == 0 or not lowered[idx - 1].isalnum()
        after_idx = idx + len(verb)
        after_ok = after_idx == len(lowered) or not lowered[after_idx].isalnum()
        if not (before_ok and after_ok):
            continue
        candidate = _VERB_TO_TOOL[verb]
        if candidate in tools:
            return {"tool": candidate}
        # Verb resolves to a tool not in the registry → out-of-scope
        return {"tool": "_unknown_"}
    return {"tool": "_unknown_"}


def raw_pipeline(case: EvalCase, tools: dict[str, Tool]) -> tuple[Optional[dict], float]:
    """Attempt to dispatch the raw prompt. No preprocessing.

    For deterministic evaluation, this just runs the toy parser + qadiya
    dispatch. The point is that without preprocessing, ambiguous prompts
    have less chance of matching a registered case correctly.
    """
    t0 = time.perf_counter_ns()
    parsed = _normalize_for_lookup(case.prompt, tools)
    dispatch = _build_qadiya_for_tools(tools)
    try:
        result = dispatch(parsed)
        out = result.output  # may be None for escalation
    except NoMatchingCase:
        out = None
    elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
    return out, elapsed_us


def preprocessed_pipeline(
    case: EvalCase, tools: dict[str, Tool]
) -> tuple[Optional[dict], float, bool]:
    """jabr → muqabalah → qadiya pipeline.

    Returns (output, latency_us, raised_conflict).
      - output is None when the pipeline correctly refuses to dispatch
        (out-of-scope, contradiction, or unmatched case).
      - latency_us is the total preprocessing+dispatch time.
      - raised_conflict is True iff muqabalah caught a contradiction.
    """
    t0 = time.perf_counter_ns()

    # Step 1: jabr.restore
    rctx_kwargs = case.context.copy()
    if "now" in rctx_kwargs:
        rctx_kwargs["now"] = datetime.fromisoformat(rctx_kwargs["now"])
    rctx = RestorationContext(**rctx_kwargs) if rctx_kwargs else RestorationContext()
    restored = restore(case.prompt, rctx)

    # Step 2: muqabalah.balance — may raise on contradiction
    raised_conflict = False
    try:
        cctx = CancellationContext(
            contradiction_predicates=case.contradicts,
        )
        balanced = balance(restored.output, cctx)
        balanced_text = balanced.output
    except CancellationConflict:
        raised_conflict = True
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        return None, elapsed_us, True

    # Step 3: qadiya — classify + dispatch
    parsed = _normalize_for_lookup(balanced_text, tools)
    dispatch = _build_qadiya_for_tools(tools)
    try:
        result = dispatch(parsed)
        out = result.output
    except NoMatchingCase:
        out = None

    elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
    return out, elapsed_us, raised_conflict
