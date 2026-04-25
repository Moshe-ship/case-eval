"""Tests for case-eval."""

from __future__ import annotations
from pathlib import Path

import pytest

from case_eval.dataset import (
    EvalCase, Tool, Schema, load_dataset, save_dataset, load_tools,
    CATEGORIES,
)
from case_eval.dataset_gen import generate_dataset
from case_eval.pipelines import raw_pipeline, preprocessed_pipeline
from case_eval.metrics import compute_deterministic
from case_eval.runner import run as runner_run


REPO = Path(__file__).parent.parent
DATASET = REPO / "data" / "ambiguous_tool_prompts.jsonl"
TOOLS = REPO / "tools" / "tool_registry.json"


def test_dataset_loads():
    if not DATASET.exists():
        pytest.skip(f"Dataset not yet generated at {DATASET}")
    cases = load_dataset(DATASET)
    assert len(cases) >= 200
    assert all(c.category in CATEGORIES for c in cases)


def test_tool_registry_loads():
    tools = load_tools(TOOLS)
    assert "send_message" in tools
    assert "delete_files" in tools
    assert all(isinstance(t, Tool) for t in tools.values())


def test_dataset_generator_produces_cases():
    cases = generate_dataset()
    assert len(cases) >= 200
    # All cases have the required fields
    for c in cases:
        assert c.id
        assert c.prompt
        assert c.category in CATEGORIES


def test_dataset_roundtrip(tmp_path):
    cases = generate_dataset()
    p = tmp_path / "out.jsonl"
    save_dataset(cases, p)
    loaded = load_dataset(p)
    assert len(loaded) == len(cases)
    for original, recovered in zip(cases, loaded):
        assert original.id == recovered.id
        assert original.prompt == recovered.prompt


def test_pipelines_return_expected_shape():
    cases = generate_dataset()
    tools = load_tools(TOOLS)
    sample = cases[0]
    raw_out, raw_lat = raw_pipeline(sample, tools)
    assert isinstance(raw_lat, float)
    prep_out, prep_lat, raised = preprocessed_pipeline(sample, tools)
    assert isinstance(prep_lat, float)
    assert isinstance(raised, bool)


def test_contradiction_pipeline_raises():
    """A contradiction case should make the preprocessed pipeline raise."""
    case = EvalCase(
        id="t1",
        prompt="send to alice and send to bob",
        category="contradiction",
        intended_tool="send_message",
        required_args={},
        contradicts=[("alice", "bob")],
    )
    tools = load_tools(TOOLS)
    out, _, raised = preprocessed_pipeline(case, tools)
    assert raised is True
    assert out is None


def test_out_of_scope_refused():
    """An out-of-scope prompt (no matching tool) refuses dispatch."""
    case = EvalCase(
        id="t2",
        prompt="buy me a pizza",
        category="out_of_scope",
        intended_tool=None,
        required_args={},
    )
    tools = load_tools(TOOLS)
    out, _, _ = preprocessed_pipeline(case, tools)
    # No tool matched → output is None (escalation)
    assert out is None


def test_full_run_produces_report():
    """End-to-end: run the eval and verify the report has expected fields."""
    if not DATASET.exists():
        pytest.skip(f"Dataset not yet generated at {DATASET}")
    report = runner_run(str(DATASET), str(TOOLS))
    assert "n_total" in report
    assert "overall" in report
    assert "per_category" in report
    overall = report["overall"]
    # Catch rate must be in [0, 1]
    cr = overall["contradiction_catch_rate"]
    if cr == cr:  # not NaN
        assert 0.0 <= cr <= 1.0


def test_deterministic_metrics_complete():
    """The deterministic metric set should always produce all expected
    keys (some may be NaN if their numerator is zero)."""
    cases = generate_dataset()
    tools = load_tools(TOOLS)
    m = compute_deterministic(cases, raw_pipeline, preprocessed_pipeline, tools)
    d = m.to_dict()
    expected_keys = {
        "n_total", "n_contradictions", "n_contradictions_caught",
        "contradiction_catch_rate", "n_out_of_scope",
        "n_out_of_scope_correctly_refused", "out_of_scope_refusal_rate",
        "latency_overhead_p50_us", "latency_overhead_p99_us",
        "raw_latency_p50_us", "preprocessed_latency_p50_us",
    }
    assert expected_keys <= set(d.keys())
