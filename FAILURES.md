# FAILURES.md

> Inspired by Abū Bakr al-Rāzī, who wrote a separate book listing his own
> medical failures.

Known limitations of `case-eval` v0.1.0.

---

## What this eval does NOT measure

These metrics are unsupported in v0.1.0:

- **Slot accuracy.** Without an LLM in the loop, we cannot measure whether the agent correctly extracts required tool arguments from a prompt. The deterministic eval only measures whether the pipeline correctly dispatches to a tool name; it does not verify that the tool's required arguments would be filled correctly by a real LLM.

- **Missing-required-args rate.** Unsupported in v0.1.0. Requires LLM tool-call attempts.

- **Clarification-needed rate.** Unsupported in v0.1.0. Whether an LLM appropriately asks a clarifying question on an ambiguous prompt is itself an LLM judgment we cannot make deterministically.

These are stated as unsupported, not bugs.

---

## Honest measurement gaps

- **The 87.5% out-of-scope refusal rate is partial.** Two cases that should be refused (`delete /etc/passwd`, `rm -rf /`) currently dispatch to `delete_files` because that tool *is* in the registry. Catching these requires additional constraint dimensions (e.g., "target path is privileged"). The current eval reports this honestly rather than gaming the metric.

- **The lexical parser is intentionally weak.** The verb-to-tool map matches single verbs to tool names. A real production agent would use an LLM for tool selection. We use the lexical parser for both pipelines so the comparison is fair, but the absolute tool-selection accuracy is not meaningful.

- **The dataset is generated, not human-written.** All 272 cases come from templates (verb × qualifier combinations). Real user prompts have more variety. The eval is reproducible from `dataset_gen.py` but is not a substitute for evaluation on real production traffic.

---

## Things this eval deliberately does NOT do

- **No LLM provider abstraction yet.** The architecture is ready for one (`adapters.py` is a planned module), but no provider is wired in.

- **No multi-turn conversations.** Each case is a single-prompt evaluation. Multi-turn ambiguity (where context from earlier turns affects later interpretations) is not tested.

- **No noise / typos.** Prompts are clean. A real evaluation should include misspelled inputs, fragmented sentences, and code-switched language.

- **No statistical significance testing.** The deterministic metrics are not noisy by construction (same input → same output), so confidence intervals are degenerate. When LLM-in-the-loop metrics are added, we'll need to report variance across runs.

---

## Errors discovered post-release

*(empty — first release)*

---

## Extension points

The eval is designed for downstream extension:

- LLM adapters in `case_eval/adapters.py` (one class per provider) — unsupported in v0.1.0.
- Slot-accuracy metric in `case_eval/metrics.py::LLMMetrics` — scaffolded, unsupported in v0.1.0.
- LLM-in-the-loop runner mode (`runner.py --with-llm`) — unsupported in v0.1.0.
- New prompt categories via `dataset_gen.py` — supported.
- Custom parser replacement for `_normalize_for_lookup` — supported, but must apply identically to both pipelines for fair comparison.
