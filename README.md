
# SLM-QuantBench

SLM-QuantBench is a Python package for benchmarking **quantized SLMs (small language models)** in agent contexts.
The package focuses on **behavioral** evaluation (planning depth, tool-invocation accuracy, hallucination tendency, action correctness) rather than just model-level metrics, and provides an extensible harness to run agents across different runtimes and quantizations.

Implemented features (v0.0.1 MVP):

1. Agent-behavior metrics suite (slm_quantbench.metrics)
   - Metrics: PlanningDepth, ToolInvocationAccuracy, HallucinationRate, ActionCorrectness.

2. Multi-runtime model loader + quantization method support (slm_quantbench.runtime)
   - RuntimeAdapter interface and adapters: LocalMockAdapter, HFBitsAndBytesAdapter (stub), LlamaCppAdapter (stub).

3. Agent orchestration layer / adapters (slm_quantbench.agent)
   - AgentAdapter interface and adapters: SimpleFunctionAgentAdapter, LangChainAdapter (stub), AutoGenAdapter (stub).

4. Reproducible experimental runner (slm_quantbench.experiment)
   - ExperimentRunner supports config dict / JSON / YAML input, deterministic seeding, session & metric logging, and manifest output.

5. Tool-call tracing + ground-truth action checker (slm_quantbench.tool_checker)
   - ToolChecker with exact and fuzzy matching, alignment, and detailed match results.

6. Hallucination detector for tools & facts (slm_quantbench.hallucination)
   - ToolHallucinationDetector, FactHallucinationDetector, and verifier interfaces.

7. Behavioral drift visualizations & diffs (slm_quantbench.viz)
   - render_session_diff() produces a side-by-side HTML unified diff of two AgentSessions.

8. Latency / memory / tokens / throughput profiling (slm_quantbench.profiling)
   - profile_callable() collects cold/steady latencies, RSS memory, optional GPU memory (via pynvml), and returns structured metrics.

9. Scenario & benchmark library (slm_quantbench.scenarios + benchmarks/scenarios/)
   - Several JSONL scenario files stressing planning, tool use, retrieval, and multi-tool tasks.

10. A/B testing harness & statistical analysis (slm_quantbench.stats)
    - Paired t-test (uses scipy if available), Wilcoxon, bootstrap CI, Cohen's d, Cliff's delta, Benjamini-Hochberg correction, and compare_conditions().

11. Token-level and probability tracing (slm_quantbench.logits)
    - Utilities: softmax(), kl_divergence(), topk_from_logits(), compare_logits_topk(), and save/load helpers.

12. Calibration & prompt-sensitivity tests (slm_quantbench.sensitivity)
    - Perturbation generators and PromptSensitivityRunner to sweep prompts and temperatures.

13. Human evaluation interface & annotation export (slm_quantbench.human_eval)
    - export_for_human_eval() writes sessions.jsonl and generates a static annotator HTML for offline annotation.

14. Plugin system (slm_quantbench.plugins)
    - Decorator-based registration for metrics, runtimes, and toolcheckers and optional entry-point discovery.

15. Automated report generation (slm_quantbench.report)
    - Generate quick HTML reports and a notebook template for further analysis.

Quick start (minimal)

```py
from slm_quantbench.experiment import ExperimentRunner

cfg = {
    "experiment": {"id":"exp_demo"},
    "random_seed": 42,
    "models": [{"name":"mock-model","source":"local","quantization":None,"runtime":"local","path":None}],
    "agents": [{"type":"simple-fn"}],
    "scenarios": [{"id":"s1","prompt":"Search and summarize X","model_spec":{}}],
    "runs": {"repetitions": 1, "max_turns": 3}
}

er = ExperimentRunner(base_output='./experiments')
res = er.run_from_dict(cfg)
print('Experiment output dir:', res.output_dir)
from slm_quantbench.report import generate_html_report
generate_html_report(res.output_dir, res.output_dir + '/report.html')
```

Documentation & examples

See `docs/` for API overview, developer notes, and contribution guidelines. A runnable `sample_notebook.ipynb` demonstrates a simple end-to-end example using the mock runtime and agent.

Tests & CI

Tests are located in `tests/` and designed to run on CPU-only CI runners. The package aims for small fast smoke tests in CI; heavier integrations (real HF models) are optional and gated behind runtime extras.

Contributing

See `CONTRIBUTING.md` for guidelines on adding features, style, and testing requirements.

---
