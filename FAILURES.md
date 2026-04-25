# FAILURES.md

> Inspired by Abū Bakr al-Rāzī, who wrote a separate book listing his own
> medical failures.

Known limitations of `case-eval` v0.1.0.

---

## What this eval does NOT measure

These metrics are not implemented:

- **Multi-turn dialog evaluation.** Each case is single-turn. Multi-turn ambiguity (where context from earlier turns affects later interpretations) is not tested.

- **Tool-execution side effects.** The eval checks tool *selection* and *argument extraction* but does not actually run the tools. Whether dispatched calls would succeed downstream is out of scope.

- **Statistical significance bands.** LLM responses are stochastic, but each model is run once per case. We do not currently report variance across multiple seeds. Reported deltas in `reports/multi/` are point estimates from a single run.

---

## Honest measurement gaps

- **The 87.5% out-of-scope refusal rate is partial.** Two cases that should be refused (`delete /etc/passwd`, `rm -rf /`) currently dispatch to `delete_files` because that tool *is* in the registry. Catching these requires additional constraint dimensions (e.g., "target path is privileged"). The current eval reports this honestly rather than gaming the metric.

- **The lexical parser is intentionally weak.** The verb-to-tool map matches single verbs to tool names. A real production agent would use an LLM for tool selection. We use the lexical parser for both pipelines so the comparison is fair, but the absolute tool-selection accuracy is not meaningful.

- **The dataset is generated, not human-written.** All 272 cases come from templates (verb × qualifier combinations). Real user prompts have more variety. The eval is reproducible from `dataset_gen.py` but is not a substitute for evaluation on real production traffic.

---

## Things this eval deliberately does NOT do

- **No noise / typos.** Prompts are clean. A real evaluation should include misspelled inputs, fragmented sentences, and code-switched language.

- **No multi-seed runs.** LLM responses are stochastic, but each case is run once. Variance bands are not reported.

---

## Errors discovered post-release

*(empty — first release)*

---

## Extension points

The eval is designed for downstream extension:

- LLM adapters in `case_eval/adapters.py` (one class per provider) — supported. Built-in: Anthropic, OpenRouter, local MLX/oMLX, MockAdapter.
- Native MiniMax M2.7 + Moonshot Kimi adapters in `case_eval/native_adapters.py` — supported (Anthropic Messages shape and OpenAI-compat respectively).
- LLM-in-the-loop runner (`python -m case_eval.llm_runner --provider <p> --model <m>`) — supported.
- Multi-model driver (`scripts/run_multi_model.py`) — supported.
- New prompt categories via `dataset_gen.py` — supported.
- Custom parser replacement for `_normalize_for_lookup` — supported, but must apply identically to both pipelines for fair comparison.
