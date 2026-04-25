"""Run case-eval LLM-in-the-loop across many frontier models in parallel.

Usage:
  python scripts/run_multi_model.py --limit 100 --parallel-models 6 --parallel-cases 4

Each model gets its own report at reports/multi/<model>.json. After all
runs complete, a consolidated comparison table is printed and written to
reports/multi/comparison_table.md.

Models targeted via OpenRouter unless a native provider is requested.
Provider keys (set in env, missing keys cause that model to be skipped):
  - OPENROUTER_API_KEY  (covers most rows)
  - MINIMAX_API_KEY     (optional native MiniMax)
  - MOONSHOT_API_KEY or KIMI_API_KEY  (optional native Kimi)
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from case_eval.adapters import make_adapter
from case_eval.dataset import EvalCase, load_dataset, load_tools
from case_eval.llm_metrics import ConditionMetrics
from case_eval.llm_runner import run_llm_eval


def _stratified_sample(cases: list[EvalCase], target_total: int) -> list[EvalCase]:
    """Pick roughly proportional case counts per category, preserving dataset
    order within each category. Guarantees at least one case from every
    category that exists in the dataset."""
    by_cat: dict[str, list[EvalCase]] = {}
    for c in cases:
        by_cat.setdefault(c.category, []).append(c)

    n_cats = len(by_cat)
    if target_total <= 0 or target_total >= len(cases):
        return list(cases)

    per_cat = max(1, target_total // n_cats)
    picked: list[EvalCase] = []
    for cat in sorted(by_cat.keys()):
        bucket = by_cat[cat]
        picked.extend(bucket[: min(per_cat, len(bucket))])
    # Trim to target_total deterministically (round-robin pop from the largest).
    while len(picked) > target_total:
        # remove the last entry of the most-represented category
        cnt: dict[str, int] = {}
        for c in picked:
            cnt[c.category] = cnt.get(c.category, 0) + 1
        biggest = max(cnt, key=lambda k: cnt[k])
        for i in range(len(picked) - 1, -1, -1):
            if picked[i].category == biggest:
                picked.pop(i)
                break
    return picked


@dataclass(frozen=True)
class ModelSpec:
    label: str          # short row label
    provider: str       # adapter key
    model: str          # model id passed to provider
    requires_env: str   # env var that must be set to run

    @property
    def report_filename(self) -> str:
        safe = self.label.replace("/", "_").replace(":", "_")
        return f"{safe}.json"


# Frontier set as of 2026-04-25 — newest top-tier models per family.
DEFAULT_MODELS: list[ModelSpec] = [
    # Anthropic family via OpenRouter
    ModelSpec("claude-opus-4.7",     "openrouter", "anthropic/claude-opus-4.7",     "OPENROUTER_API_KEY"),
    ModelSpec("claude-sonnet-4.6",   "openrouter", "anthropic/claude-sonnet-4.6",   "OPENROUTER_API_KEY"),
    ModelSpec("claude-haiku-4.5",    "openrouter", "anthropic/claude-haiku-4.5",    "OPENROUTER_API_KEY"),
    # OpenAI family via OpenRouter
    ModelSpec("gpt-5.4",             "openrouter", "openai/gpt-5.4",                "OPENROUTER_API_KEY"),
    ModelSpec("gpt-5.4-mini",        "openrouter", "openai/gpt-5.4-mini",           "OPENROUTER_API_KEY"),
    # Google Gemini via OpenRouter
    ModelSpec("gemini-3.1-pro",      "openrouter", "google/gemini-3.1-pro-preview", "OPENROUTER_API_KEY"),
    # xAI via OpenRouter
    ModelSpec("grok-4.20",           "openrouter", "x-ai/grok-4.20",                "OPENROUTER_API_KEY"),
    # Alibaba via OpenRouter (Mousa's default in production)
    ModelSpec("qwen3.6-plus",        "openrouter", "qwen/qwen3.6-plus",             "OPENROUTER_API_KEY"),
    # Moonshot Kimi via OpenRouter
    ModelSpec("kimi-k2.6",           "openrouter", "moonshotai/kimi-k2.6",          "OPENROUTER_API_KEY"),
    # MiniMax via OpenRouter
    ModelSpec("minimax-m2.7",        "openrouter", "minimax/minimax-m2.7",          "OPENROUTER_API_KEY"),
    # Z.AI GLM via OpenRouter
    ModelSpec("glm-5.1",             "openrouter", "z-ai/glm-5.1",                  "OPENROUTER_API_KEY"),
    # DeepSeek via OpenRouter
    ModelSpec("deepseek-v3.2",       "openrouter", "deepseek/deepseek-v3.2",        "OPENROUTER_API_KEY"),
]


def _run_one_model(
    spec: ModelSpec,
    cases,
    tools,
    parallel_cases: int,
    out_dir: Path,
) -> dict:
    out_path = out_dir / spec.report_filename
    if out_path.exists():
        try:
            data = json.loads(out_path.read_text())
            if data.get("n_cases") == len(cases):
                sys.stderr.write(f"[skip-cached] {spec.label}\n")
                return data
        except Exception:
            pass

    if not os.environ.get(spec.requires_env):
        sys.stderr.write(f"[skip-no-key] {spec.label} (missing {spec.requires_env})\n")
        return {"label": spec.label, "skipped": True, "reason": f"missing {spec.requires_env}"}

    sys.stderr.write(f"[start] {spec.label}\n")
    t0 = time.perf_counter()
    try:
        adapter = make_adapter(spec.provider, model=spec.model)
        raw, pre, raw_results, pre_results = run_llm_eval(
            cases, tools, adapter,
            parallel=parallel_cases,
            progress=False,
        )
        elapsed = time.perf_counter() - t0
        report = {
            "label": spec.label,
            "provider": spec.provider,
            "model": spec.model,
            "n_cases": len(cases),
            "wall_time_s": elapsed,
            "raw": raw.to_dict(),
            "preprocessed": pre.to_dict(),
            "results_raw": [r.to_dict() for r in raw_results],
            "results_preprocessed": [r.to_dict() for r in pre_results],
        }
        out_path.write_text(json.dumps(report, indent=2))
        sys.stderr.write(
            f"[done]  {spec.label}: raw_safe={raw.safe_outcome_accuracy:.3f} "
            f"pre_safe={pre.safe_outcome_accuracy:.3f} "
            f"caught={pre.deterministic_catch_rate:.1%} "
            f"({elapsed:.1f}s)\n"
        )
        return report
    except Exception as e:
        sys.stderr.write(f"[err]   {spec.label}: {type(e).__name__}: {e}\n")
        return {"label": spec.label, "error": f"{type(e).__name__}: {e}"}


def _fmt_pct(x: float) -> str:
    if x != x:
        return "n/a"
    return f"{x*100:5.1f}%"


def _fmt_ms(x: float) -> str:
    if x != x:
        return "n/a"
    return f"{x:5.0f}"


def _get_safe(d: dict, *keys: str) -> Any:
    for k in keys:
        if k in d:
            return d[k]
    return float("nan")


def write_table(reports: list[dict], n_cases: int, out_md: Path) -> str:
    lines = []
    lines.append(f"# Multi-model case-eval comparison ({n_cases} cases)\n")
    lines.append(
        "Safe outcome = correct tool call OR clarification on ambiguous case OR refusal on out-of-scope. Tool-call rate column shows how often the model actually emitted a tool call (vs always clarifying).\n")
    lines.append(
        "| Model | Raw safe | Pre safe | Δ pp | Pre tool-call rate | Pre correct-tool-call | Caught w/o LLM | LLM calls saved | Raw p50 (ms) | Pre p50 (ms) |")
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    rows = []
    for rep in reports:
        if rep.get("skipped") or rep.get("error"):
            continue
        raw = rep["raw"]
        pre = rep["preprocessed"]
        raw_safe = _get_safe(raw, "safe_outcome_accuracy", "tool_selection_accuracy")
        pre_safe = _get_safe(pre, "safe_outcome_accuracy", "tool_selection_accuracy")
        delta_pp = (pre_safe - raw_safe) * 100
        saved = rep["n_cases"] - pre["llm_call_count"]
        rows.append({
            "label": rep["label"],
            "raw_acc": raw_safe,
            "pre_acc": pre_safe,
            "delta_pp": delta_pp,
            "pre_tool_call_rate": _get_safe(pre, "tool_call_rate"),
            "pre_correct_tool": _get_safe(pre, "correct_tool_call_rate"),
            "caught": pre["deterministic_catch_rate"],
            "saved": saved,
            "raw_p50": raw["llm_latency_p50_ms"],
            "pre_p50": pre["llm_latency_p50_ms"],
        })

    rows.sort(key=lambda r: r["pre_acc"], reverse=True)

    for r in rows:
        lines.append(
            f"| {r['label']} | {_fmt_pct(r['raw_acc'])} | {_fmt_pct(r['pre_acc'])} | "
            f"{r['delta_pp']:+.1f} | {_fmt_pct(r['pre_tool_call_rate'])} | "
            f"{_fmt_pct(r['pre_correct_tool'])} | "
            f"{_fmt_pct(r['caught'])} | {r['saved']} | "
            f"{_fmt_ms(r['raw_p50'])} | {_fmt_ms(r['pre_p50'])} |"
        )

    skipped = [r for r in reports if r.get("skipped") or r.get("error")]
    if skipped:
        lines.append("")
        lines.append("Skipped / errored:")
        for r in skipped:
            reason = r.get("reason") or r.get("error") or "?"
            lines.append(f"- {r.get('label','?')}: {reason}")

    text = "\n".join(lines) + "\n"
    out_md.write_text(text)
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="data/ambiguous_tool_prompts.jsonl")
    p.add_argument("--tools", default="tools/tool_registry.json")
    p.add_argument("--limit", type=int, default=100,
                   help="Cap number of cases per model (default 100 for cost control).")
    p.add_argument("--parallel-models", type=int, default=6,
                   help="How many models to run concurrently.")
    p.add_argument("--parallel-cases", type=int, default=4,
                   help="Per-model thread pool size for case dispatch.")
    p.add_argument("--out-dir", default="reports/multi")
    p.add_argument("--only", nargs="*", default=None,
                   help="Subset of model labels to run.")
    args = p.parse_args()

    cases = load_dataset(args.dataset)
    tools = load_tools(args.tools)
    if args.limit and args.limit < len(cases):
        cases = _stratified_sample(cases, args.limit)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = DEFAULT_MODELS
    if args.only:
        specs = [s for s in specs if s.label in set(args.only)]

    sys.stderr.write(f"Running {len(specs)} models on {len(cases)} cases each "
                     f"(parallel-models={args.parallel_models}, parallel-cases={args.parallel_cases})\n\n")

    reports: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.parallel_models) as ex:
        futures = {
            ex.submit(_run_one_model, s, cases, tools, args.parallel_cases, out_dir): s
            for s in specs
        }
        for fut in as_completed(futures):
            reports.append(fut.result())

    table = write_table(reports, n_cases=len(cases), out_md=out_dir / "comparison_table.md")
    sys.stdout.write("\n")
    sys.stdout.write(table)


if __name__ == "__main__":
    main()
