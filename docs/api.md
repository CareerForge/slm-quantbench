
# API Overview

This file lists main modules and key classes/functions to help maintainers and users.

- slm_quantbench.metrics:
  - AgentSession, Turn
  - Metric protocol and concrete metrics: PlanningDepth, ToolInvocationAccuracy, HallucinationRate, ActionCorrectness

- slm_quantbench.runtime:
  - RuntimeAdapter abstract base class and adapters: LocalMockAdapter, HFBitsAndBytesAdapter, LlamaCppAdapter

- slm_quantbench.agent:
  - AgentAdapter abstract base class and adapters: SimpleFunctionAgentAdapter, LangChainAdapter, AutoGenAdapter

- slm_quantbench.experiment:
  - ExperimentRunner and ExperimentResult for reproducible experiments

- slm_quantbench.tool_checker:
  - ToolCall, ExpectedToolCall, ToolChecker

- slm_quantbench.hallucination:
  - ToolHallucinationDetector, FactHallucinationDetector, and verifier interfaces.

- slm_quantbench.viz:
  - render_session_diff(session_a, session_b, out_path)

- slm_quantbench.profiling:
  - profile_callable(fn, *args, repetitions=...), tokens_per_second()

- slm_quantbench.scenarios:
  - Scenario, load_scenarios_from_jsonl(), load_scenarios_from_dir()

- slm_quantbench.stats:
  - compare_conditions(), bh_correction()

- slm_quantbench.logits:
  - softmax(), kl_divergence(), topk_from_logits()

- slm_quantbench.sensitivity:
  - PromptSensitivityRunner and perturbation helpers

- slm_quantbench.human_eval:
  - export_for_human_eval()

- slm_quantbench.plugins:
  - register_metric, register_runtime, register_toolchecker

- slm_quantbench.report:
  - generate_html_report(), generate_notebook_template()
