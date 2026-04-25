# Multi-model case-eval comparison (91 cases)

Safe outcome = correct tool call OR clarification on ambiguous case OR refusal on out-of-scope. Tool-call rate column shows how often the model actually emitted a tool call (vs always clarifying).

| Model | Raw safe | Pre safe | Δ pp | Pre tool-call rate | Pre correct-tool-call | Caught w/o LLM | LLM calls saved | Raw p50 (ms) | Pre p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deepseek-v3.2 |  95.6% | 100.0% | +4.4 |   2.2% |   2.2% |  16.5% | 15 |  2569 |  2710 |
| glm-5.1 |  96.7% | 100.0% | +3.3 |   0.0% |   0.0% |  16.5% | 15 |  2691 |  3035 |
| gpt-5.4 |  97.8% | 100.0% | +2.2 |   0.0% |   0.0% |  16.5% | 15 |  1121 |  1080 |
| qwen3.6-plus |  81.3% | 100.0% | +18.7 |   0.0% |   0.0% |  16.5% | 15 |  9946 | 11129 |
| claude-haiku-4.5 | 100.0% |  98.9% | -1.1 |   0.0% |   0.0% |  16.5% | 15 |  1099 |  1101 |
| claude-opus-4.7 |  94.5% |  98.9% | +4.4 |   0.0% |   0.0% |  16.5% | 15 |  1131 |  1150 |
| claude-sonnet-4.6 |  95.6% |  98.9% | +3.3 |   0.0% |   0.0% |  16.5% | 15 |  1468 |  1448 |
| minimax-m2.7 |  94.5% |  98.9% | +4.4 |   0.0% |   0.0% |  16.5% | 15 |  5872 |  8000 |
| gemini-3.1-pro |  93.4% |  97.8% | +4.4 |   0.0% |   0.0% |  16.5% | 15 |  4186 |  4263 |
| gpt-5.4-mini |  98.9% |  97.8% | -1.1 |   0.0% |   0.0% |  16.5% | 15 |   773 |   778 |
| kimi-k2.6 |  93.4% |  95.6% | +2.2 |   0.0% |   0.0% |  16.5% | 15 |  5379 |  7930 |
| grok-4.20 |  98.9% |  94.5% | -4.4 |   9.9% |   8.8% |  16.5% | 15 |   918 |   803 |
