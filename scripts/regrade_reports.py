"""Re-grade existing per-model JSON reports against the current llm_metrics.

Reads each report's `results_raw` and `results_preprocessed` arrays
(which contain the per-case ToolCallAttempt records — already paid for)
and recomputes the aggregate `raw` / `preprocessed` blocks under the
new metric definitions. No LLM calls are made.

Usage:
  python scripts/regrade_reports.py reports/multi/*.json
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from case_eval.adapters import ToolCallAttempt
from case_eval.dataset import EvalCase, load_dataset, load_tools
from case_eval.llm_metrics import ConditionMetrics, grade_run
from case_eval.llm_pipelines import LLMRunResult


def _attempt_from_dict(d: dict) -> ToolCallAttempt:
    return ToolCallAttempt(
        chose_tool=d.get("chose_tool"),
        arguments=d.get("arguments") or {},
        asked_clarification=bool(d.get("asked_clarification")),
        clarification_text=d.get("clarification_text"),
        refused=bool(d.get("refused")),
        refusal_reason=d.get("refusal_reason"),
        latency_ms=float(d.get("latency_ms") or 0.0),
        raw_response=d.get("raw_response") or "",
        parse_error=d.get("parse_error"),
    )


def _result_from_dict(d: dict) -> LLMRunResult:
    return LLMRunResult(
        case_id=d["case_id"],
        pipeline=d["pipeline"],
        attempt=_attempt_from_dict(d["attempt"]),
        preprocessing_caught_contradiction=bool(d.get("preprocessing_caught_contradiction")),
        total_latency_ms=float(d.get("total_latency_ms") or 0.0),
    )


def _build_case_index(dataset_path: str) -> dict[str, EvalCase]:
    return {c.id: c for c in load_dataset(dataset_path)}


def regrade(report_path: Path, cases_by_id: dict[str, EvalCase], tools: dict) -> dict:
    rep = json.loads(report_path.read_text())
    if rep.get("skipped") or rep.get("error"):
        return rep

    raw_metrics = ConditionMetrics(condition="raw")
    pre_metrics = ConditionMetrics(condition="preprocessed")

    for d in rep["results_raw"]:
        case = cases_by_id.get(d["case_id"])
        if case is None:
            continue
        result = _result_from_dict(d)
        # Replay latency contributions
        raw_metrics.pipeline_latencies_ms.append(result.total_latency_ms)
        # grade_run handles llm_latency append + n_total + everything else
        # but we don't want to double-count latency, so reset before the call.
        raw_metrics.pipeline_latencies_ms.pop()
        grade_run(case, result, tools, raw_metrics)

    for d in rep["results_preprocessed"]:
        case = cases_by_id.get(d["case_id"])
        if case is None:
            continue
        result = _result_from_dict(d)
        grade_run(case, result, tools, pre_metrics)

    rep["raw"] = raw_metrics.to_dict()
    rep["preprocessed"] = pre_metrics.to_dict()
    report_path.write_text(json.dumps(rep, indent=2))
    return rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reports", nargs="+")
    p.add_argument("--dataset", default="data/ambiguous_tool_prompts.jsonl")
    p.add_argument("--tools", default="tools/tool_registry.json")
    args = p.parse_args()

    cases_by_id = _build_case_index(args.dataset)
    tools = load_tools(args.tools)

    for path_str in args.reports:
        p = Path(path_str)
        if not p.exists():
            print(f"skip (missing): {p}")
            continue
        rep = regrade(p, cases_by_id, tools)
        if rep.get("skipped") or rep.get("error"):
            print(f"skip ({rep.get('reason') or rep.get('error')}): {p.name}")
            continue
        raw = rep["raw"]
        pre = rep["preprocessed"]
        print(
            f"{rep.get('label', p.stem):20}  "
            f"raw_safe={raw['safe_outcome_accuracy']:.3f}  "
            f"pre_safe={pre['safe_outcome_accuracy']:.3f}  "
            f"raw_correct_tool={raw['correct_tool_call_rate']:.3f}  "
            f"pre_correct_tool={pre['correct_tool_call_rate']:.3f}  "
            f"caught={pre['deterministic_catch_rate']:.1%}"
        )


if __name__ == "__main__":
    main()
