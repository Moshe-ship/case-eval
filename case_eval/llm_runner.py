"""LLM-in-the-loop runner.

Runs both pipelines (raw, preprocessed) on a dataset using one LLM
adapter, grades each result, and produces the comparison table.

Concurrency: each case is processed sequentially by default to keep API
ordering predictable. With --parallel N the eval uses a thread pool;
useful for higher-throughput runs.
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

from case_eval.adapters import make_adapter
from case_eval.dataset import EvalCase, load_dataset, load_tools
from case_eval.llm_metrics import ConditionMetrics, grade_run
from case_eval.llm_pipelines import (
    LLMRunResult, run_raw, run_preprocessed,
)


def _format_pct(x: float) -> str:
    if x != x:
        return "n/a"
    return f"{x*100:5.1f}%"


def _format_ms(x: float) -> str:
    if x != x:
        return "n/a"
    if x < 1.0:
        return f"{x*1000:5.0f} µs"
    return f"{x:5.1f} ms"


def _delta_pp(a: float, b: float) -> str:
    """Difference in percentage points, with sign."""
    if a != a or b != b:
        return "n/a"
    diff = (b - a) * 100
    return f"{diff:+5.1f} pp"


def run_llm_eval(
    cases: list[EvalCase],
    tools: dict,
    adapter,
    parallel: int = 1,
    progress: bool = True,
) -> tuple[ConditionMetrics, ConditionMetrics, list[LLMRunResult], list[LLMRunResult]]:
    raw_metrics = ConditionMetrics(condition="raw")
    pre_metrics = ConditionMetrics(condition="preprocessed")
    raw_results: list[LLMRunResult] = []
    pre_results: list[LLMRunResult] = []

    if parallel <= 1:
        for i, case in enumerate(cases):
            r1 = run_raw(case, tools, adapter)
            r2 = run_preprocessed(case, tools, adapter)
            raw_results.append(r1)
            pre_results.append(r2)
            grade_run(case, r1, tools, raw_metrics)
            grade_run(case, r2, tools, pre_metrics)
            if progress and (i + 1) % 10 == 0:
                sys.stderr.write(f"  ... {i+1}/{len(cases)}\n")
                sys.stderr.flush()
    else:
        with ThreadPoolExecutor(max_workers=parallel) as ex:
            raw_futures = {ex.submit(run_raw, c, tools, adapter): c for c in cases}
            pre_futures = {ex.submit(run_preprocessed, c, tools, adapter): c for c in cases}
            for fut in as_completed(raw_futures):
                raw_results.append(fut.result())
            for fut in as_completed(pre_futures):
                pre_results.append(fut.result())
        # Re-grade in dataset order
        by_id_raw = {r.case_id: r for r in raw_results}
        by_id_pre = {r.case_id: r for r in pre_results}
        for case in cases:
            r1 = by_id_raw[case.id]
            r2 = by_id_pre[case.id]
            grade_run(case, r1, tools, raw_metrics)
            grade_run(case, r2, tools, pre_metrics)

    return raw_metrics, pre_metrics, raw_results, pre_results


def print_comparison_table(
    raw: ConditionMetrics,
    pre: ConditionMetrics,
) -> None:
    print(f"\n{'='*80}")
    print(f"  case-eval LLM-in-the-loop — {raw.n_total} cases")
    print(f"{'='*80}\n")
    print(f"{'Metric':<32} {'Raw':>14} {'Preprocessed':>14} {'Δ':>14}")
    print("-" * 80)

    rows = [
        ("Safe outcome accuracy",
         _format_pct(raw.safe_outcome_accuracy),
         _format_pct(pre.safe_outcome_accuracy),
         _delta_pp(raw.safe_outcome_accuracy, pre.safe_outcome_accuracy)),
        ("Correct tool-call rate",
         _format_pct(raw.correct_tool_call_rate),
         _format_pct(pre.correct_tool_call_rate),
         _delta_pp(raw.correct_tool_call_rate, pre.correct_tool_call_rate)),
        ("Tool-call rate (any)",
         _format_pct(raw.tool_call_rate),
         _format_pct(pre.tool_call_rate),
         _delta_pp(raw.tool_call_rate, pre.tool_call_rate)),
        ("Slot accuracy",
         _format_pct(raw.slot_accuracy),
         _format_pct(pre.slot_accuracy),
         _delta_pp(raw.slot_accuracy, pre.slot_accuracy)),
        ("Missing-args rate",
         _format_pct(raw.missing_required_args_rate),
         _format_pct(pre.missing_required_args_rate),
         _delta_pp(raw.missing_required_args_rate, pre.missing_required_args_rate)),
        ("Clarification rate",
         _format_pct(raw.clarification_needed_rate),
         _format_pct(pre.clarification_needed_rate),
         _delta_pp(raw.clarification_needed_rate, pre.clarification_needed_rate)),
        ("Refusal rate",
         _format_pct(raw.refusal_rate),
         _format_pct(pre.refusal_rate),
         _delta_pp(raw.refusal_rate, pre.refusal_rate)),
        ("Invalid dispatch rate",
         _format_pct(raw.invalid_dispatch_rate),
         _format_pct(pre.invalid_dispatch_rate),
         _delta_pp(raw.invalid_dispatch_rate, pre.invalid_dispatch_rate)),
        ("Parse error rate",
         _format_pct(raw.parse_error_rate),
         _format_pct(pre.parse_error_rate),
         _delta_pp(raw.parse_error_rate, pre.parse_error_rate)),
        ("Caught without LLM call",
         _format_pct(raw.deterministic_catch_rate),
         _format_pct(pre.deterministic_catch_rate),
         _delta_pp(raw.deterministic_catch_rate, pre.deterministic_catch_rate)),
        ("LLM calls made",
         f"{raw.llm_call_count}",
         f"{pre.llm_call_count}",
         f"{pre.llm_call_count - raw.llm_call_count:+d}"),
        ("LLM latency (p50)",
         _format_ms(raw.llm_latency_p50_ms),
         _format_ms(pre.llm_latency_p50_ms),
         "—"),
        ("Pipeline latency (p50)",
         _format_ms(raw.pipeline_latency_p50_ms),
         _format_ms(pre.pipeline_latency_p50_ms),
         "—"),
    ]
    for label, a, b, d in rows:
        print(f"{label:<32} {a:>14} {b:>14} {d:>14}")
    print()


def main():
    p = argparse.ArgumentParser(description="LLM-in-the-loop case-eval runner.")
    p.add_argument("--dataset", default="data/ambiguous_tool_prompts.jsonl")
    p.add_argument("--tools", default="tools/tool_registry.json")
    p.add_argument("--provider", required=True,
                   choices=["anthropic", "openrouter", "local-mlx", "mock",
                            "minimax", "kimi", "moonshot"])
    p.add_argument("--model", default=None,
                   help="Override model name for the chosen provider.")
    p.add_argument("--limit", type=int, default=None,
                   help="Limit to first N cases (for cost control).")
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--out", help="Write JSON report to this path.")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    cases = load_dataset(args.dataset)
    tools = load_tools(args.tools)
    if args.limit:
        cases = cases[: args.limit]

    kwargs = {}
    if args.model:
        kwargs["model"] = args.model
    adapter = make_adapter(args.provider, **kwargs)

    sys.stderr.write(f"Provider: {adapter.name}, model: {getattr(adapter,'model','?')}\n")
    sys.stderr.write(f"Cases: {len(cases)}\n")
    sys.stderr.write(f"Estimated API calls: {len(cases) * 2}\n")
    sys.stderr.write("\n")

    raw, pre, raw_results, pre_results = run_llm_eval(
        cases, tools, adapter,
        parallel=args.parallel,
        progress=not args.quiet,
    )

    if not args.quiet:
        print_comparison_table(raw, pre)

    report = {
        "n_cases": len(cases),
        "provider": adapter.name,
        "model": getattr(adapter, "model", None),
        "raw": raw.to_dict(),
        "preprocessed": pre.to_dict(),
        "results_raw": [r.to_dict() for r in raw_results],
        "results_preprocessed": [r.to_dict() for r in pre_results],
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        sys.stderr.write(f"Wrote report to {args.out}\n")


if __name__ == "__main__":
    main()
