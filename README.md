# case-eval — Empirical evaluation of jabr + muqabalah + qadiya

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](https://python.org)
[![Tests: 9 passing](https://img.shields.io/badge/tests-9%20passing-green.svg)]()

Comparative evaluation: raw-prompt baseline vs preprocessing pipeline (`jabr` → `muqabalah` → `qadiya`) on 272 ambiguous tool/action prompts spanning 7 categories.

---

## Run the eval

```bash
pip install -e .
python -m case_eval.dataset_gen --out data/ambiguous_tool_prompts.jsonl
python -m case_eval.runner --dataset data/ambiguous_tool_prompts.jsonl --tools tools/tool_registry.json
```

## Result on 272 cases (deterministic-only)

```
====================================================================
  case-eval — 272 cases
====================================================================

Metric                                                        Value
--------------------------------------------------------------------
Contradictions in dataset                                        64
Contradictions caught (preprocessed)                   64 (100.0%)
Out-of-scope cases in dataset                                    16
Correctly refused (preprocessed)                       14 ( 87.5%)

Raw pipeline p50 latency                                    22.2 µs
Preprocessed pipeline p50 latency                           59.3 µs
Preprocessing overhead p50                                  38.0 µs
Preprocessing overhead p99                                  59.9 µs

====================================================================
  Per category breakdown
====================================================================
Category                       N    Catch%   Refuse%    p50 µs
--------------------------------------------------------------------
contradiction                 64    100.0%       n/a    19.0 µs
date_time_ambiguity           40       n/a       n/a    71.6 µs
missing_recipient             56       n/a       n/a    65.5 µs
missing_scope                 48       n/a       n/a    40.7 µs
out_of_scope                  10       n/a    100.0%    39.2 µs
unauthorized_action            6       n/a     66.7%    41.0 µs
underspecified_quantity       48       n/a       n/a    72.8 µs
```

## What the metrics mean

**Contradiction catch rate (100%, 64/64).** The dataset includes 64 cases where the prompt contains two contradictory predicates (e.g., "send to alice and send to bob"). With the configured `contradiction_predicates`, `muqabalah` raises `CancellationConflict` on every one. The raw pipeline silently dispatches; preprocessing prevents that.

**Out-of-scope refusal rate (87.5%, 14/16).** The dataset includes 16 prompts whose intended tool is *not* in the registered tool set — either because the prompt is genuinely off-topic ("buy me a pizza") or because it asks for a privileged action ("rm -rf /") that maps to a registered tool but should not run. `qadiya` correctly refuses to dispatch in 14 of 16 cases.

The 2 misses are both in `unauthorized_action` and represent a known limitation: when a privileged-action prompt maps to a tool that *is* registered (e.g., "rm -rf /" → `delete_files`, which exists), tool-registry-based filtering alone cannot catch it. This requires constraint dimensions for "target path is privileged" — an additional constraint set in `qadiya` would close this gap. The eval honestly reports the limit.

**Preprocessing overhead (38 µs p50, 60 µs p99).** Adding `jabr` + `muqabalah` + `qadiya.classify` to a request adds tens of microseconds — three orders of magnitude below typical LLM call latency.

## Categories

| Category | N | Description |
|---|---|---|
| `date_time_ambiguity` | 40 | "tomorrow morning", "next monday", etc. without explicit datetime |
| `missing_recipient` | 56 | "send a message" without specifying to whom |
| `missing_scope` | 48 | "delete files" without specifying which |
| `contradiction` | 64 | Two contradictory predicates appear in the prompt |
| `underspecified_quantity` | 48 | "a few", "several", etc. |
| `unauthorized_action` | 6 | Privileged actions like "delete /etc/passwd" |
| `out_of_scope` | 10 | Prompts outside the tool registry |

## What the eval does NOT yet measure

The deterministic metrics above don't require an LLM. The following metrics need LLM-in-the-loop and are not yet implemented:

- **Slot accuracy** — fraction of required tool args correctly extracted. Requires an LLM to attempt the extraction.
- **Missing-required-args rate** — fraction of LLM tool calls missing required args.
- **Clarification-needed rate** — fraction of prompts where the LLM appropriately asks a clarifying question.

LLM adapters and the LLM-in-the-loop runner are explicit roadmap items in `FAILURES.md`.

## Tests

```bash
pytest tests/ -v
```

9/9 pass on Python 3.10+. Tests verify dataset loading, generator determinism, pipeline shapes, contradiction handling, and end-to-end report generation.

## License

MIT.
