"""Eval runner. Reports deterministic metrics comparing raw vs
preprocessed pipelines on the dataset."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

from case_eval.dataset import EvalCase, load_dataset, load_tools
from case_eval.metrics import (
    DeterministicMetrics, compute_deterministic, _quantile,
)
from case_eval.pipelines import raw_pipeline, preprocessed_pipeline


def _format_pct(x: float) -> str:
    if x != x:  # NaN
        return "n/a"
    return f"{x*100:5.1f}%"


def _format_us(x: float) -> str:
    if x != x:
        return "n/a"
    return f"{x:6.1f} µs"


def run(
    dataset_path: str,
    tools_path: str,
) -> dict:
    cases = load_dataset(dataset_path)
    tools = load_tools(tools_path)

    metrics = compute_deterministic(
        cases, raw_pipeline, preprocessed_pipeline, tools
    )

    # Also break down by category for the report
    per_category: dict[str, DeterministicMetrics] = {}
    for c in cases:
        per_category.setdefault(c.category, DeterministicMetrics())
    for cat, m in per_category.items():
        cat_cases = [c for c in cases if c.category == cat]
        per_category[cat] = compute_deterministic(
            cat_cases, raw_pipeline, preprocessed_pipeline, tools
        )

    return {
        "n_total": metrics.n_total,
        "overall": metrics.to_dict(),
        "per_category": {
            cat: m.to_dict() for cat, m in per_category.items()
        },
    }


def print_report(report: dict) -> None:
    o = report["overall"]
    n = report["n_total"]
    print(f"\n{'='*68}")
    print(f"  case-eval — {n} cases")
    print(f"{'='*68}\n")

    print(f"{'Metric':<46} {'Value':>20}")
    print("-" * 68)
    print(f"{'Contradictions in dataset':<46} {o['n_contradictions']:>20}")
    print(f"{'Contradictions caught (preprocessed)':<46} "
          f"{o['n_contradictions_caught']:>10} "
          f"({_format_pct(o['contradiction_catch_rate'])})")
    print(f"{'Out-of-scope cases in dataset':<46} {o['n_out_of_scope']:>20}")
    print(f"{'Correctly refused (preprocessed)':<46} "
          f"{o['n_out_of_scope_correctly_refused']:>10} "
          f"({_format_pct(o['out_of_scope_refusal_rate'])})")
    print()
    print(f"{'Raw pipeline p50 latency':<46} "
          f"{_format_us(o['raw_latency_p50_us']):>20}")
    print(f"{'Preprocessed pipeline p50 latency':<46} "
          f"{_format_us(o['preprocessed_latency_p50_us']):>20}")
    print(f"{'Preprocessing overhead p50':<46} "
          f"{_format_us(o['latency_overhead_p50_us']):>20}")
    print(f"{'Preprocessing overhead p99':<46} "
          f"{_format_us(o['latency_overhead_p99_us']):>20}")
    print()

    print(f"{'='*68}")
    print(f"  Per category breakdown")
    print(f"{'='*68}")
    print(f"{'Category':<26} {'N':>5} {'Catch%':>9} {'Refuse%':>9}  {'p50 µs':>8}")
    print("-" * 68)
    for cat, m in sorted(report["per_category"].items()):
        print(f"{cat:<26} "
              f"{m['n_total']:>5} "
              f"{_format_pct(m['contradiction_catch_rate']):>9} "
              f"{_format_pct(m['out_of_scope_refusal_rate']):>9}  "
              f"{_format_us(m['preprocessed_latency_p50_us']):>8}")
    print()


def main():
    p = argparse.ArgumentParser(description="Run case-eval deterministic metrics.")
    p.add_argument("--dataset", default="data/ambiguous_tool_prompts.jsonl")
    p.add_argument("--tools", default="tools/tool_registry.json")
    p.add_argument("--json", action="store_true", help="Emit JSON only.")
    p.add_argument("--out", help="Write JSON report to this path.")
    args = p.parse_args()

    report = run(args.dataset, args.tools)

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
