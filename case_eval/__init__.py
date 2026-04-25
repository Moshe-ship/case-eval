"""case-eval — empirical evaluation of jabr + muqabalah + qadiya as a
preprocessing pipeline against raw-prompt baselines.

Measures:
  - contradiction catch rate (deterministic — doesn't need an LLM)
  - invalid dispatch rate (deterministic)
  - latency overhead (deterministic)
  - slot accuracy (LLM-in-the-loop)
  - missing required args (LLM-in-the-loop)
  - clarification-needed rate (LLM-in-the-loop)

The deterministic metrics can be reported with no API access. The
LLM-in-the-loop metrics require a configured provider.
"""

from case_eval.dataset import (
    EvalCase,
    Tool,
    Schema,
    load_dataset,
    load_tools,
)
from case_eval.metrics import (
    DeterministicMetrics,
    LLMMetrics,
    Report,
    compute_deterministic,
)
from case_eval.pipelines import (
    raw_pipeline,
    preprocessed_pipeline,
)

__version__ = "0.1.0"
__all__ = [
    "EvalCase",
    "Tool",
    "Schema",
    "load_dataset",
    "load_tools",
    "DeterministicMetrics",
    "LLMMetrics",
    "Report",
    "compute_deterministic",
    "raw_pipeline",
    "preprocessed_pipeline",
]
