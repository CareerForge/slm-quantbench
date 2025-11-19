
from __future__ import annotations
from typing import Callable, List, Dict, Any, Optional
import random
import copy

from .metrics import PlanningDepth, ToolInvocationAccuracy, HallucinationRate, ActionCorrectness, AgentSession
from .agent import RunConfig, AgentAdapter
from .runtime import RuntimeAdapter

# simple perturbation generators
def perturb_synonym_swap(prompt: str, seed: Optional[int] = None) -> str:
    # very small deterministic synonym swap for demo
    if seed is not None:
        random.seed(seed)
    syn_map = {"quick": "fast", "buy": "purchase", "help": "assist", "restaurant": "eatery"}
    words = prompt.split()
    out = [syn_map.get(w.lower(), w) for w in words]
    return " ".join(out)

def perturb_remove_few_shot(prompt: str, seed: Optional[int] = None) -> str:
    # naive: remove lines that look like examples (lines containing 'Example' or '>>>')
    lines = prompt.splitlines()
    filtered = [ln for ln in lines if 'Example' not in ln and '>>>' not in ln]
    return "\n".join(filtered)

def perturb_add_noise(prompt: str, noise_level: float = 0.1, seed: Optional[int] = None) -> str:
    if seed is not None:
        random.seed(seed)
    words = prompt.split()
    n = len(words)
    num_noisy = max(1, int(n * noise_level))
    for i in range(num_noisy):
        idx = random.randrange(0, n)
        words[idx] = words[idx] + random.choice(['.', ',', '?'])
    return " ".join(words)

class PromptSensitivityRunner:
    \"\"\"Run prompt perturbations and generation hyperparameter sweeps to measure sensitivity of metrics.\"\"\"
    def __init__(self, agent: AgentAdapter, model: RuntimeAdapter, seed: Optional[int] = None):
        self.agent = agent
        self.model = model
        if seed is not None:
            random.seed(seed)
        self.metrics = [PlanningDepth(), ToolInvocationAccuracy(), HallucinationRate(), ActionCorrectness()]

    def _compute_metrics(self, session: AgentSession) -> Dict[str, Any]:
        out = {}
        for m in self.metrics:
            try:
                out[m.name] = m.compute(session)
            except Exception as e:
                out[m.name] = {"error": str(e)}
        return out

    def run_sensitivity(self, base_scenario: Dict[str, Any], perturbations: List[Callable[[str,int], str]], temps: List[float], runs_per_setting: int = 3, seed: Optional[int] = None) -> Dict[str, Any]:
        results = {}
        base_prompt = base_scenario.get('prompt', '')
        for p_idx, p_fn in enumerate(perturbations):
            p_name = getattr(p_fn, '__name__', f'perturb_{p_idx}')
            results[p_name] = {}
            for temp in temps:
                key = f"temp_{temp}"
                results[p_name][key] = []
                for run_i in range(runs_per_setting):
                    s_seed = None if seed is None else seed + run_i
                    pert_prompt = p_fn(base_prompt, s_seed) if callable(p_fn) else base_prompt
                    scenario = dict(base_scenario)
                    # set perturbed prompt
                    scenario['prompt'] = pert_prompt
                    # adjust run config temperature via model or agent if supported
                    run_config = RunConfig(max_turns=base_scenario.get('max_turns', 10), temperature=temp, max_tokens=base_scenario.get('max_tokens', 128))
                    # run agent
                    session = self.agent.run(self.model, scenario, run_config)
                    metrics = self._compute_metrics(session)
                    results[p_name][key].append(metrics)
        return results
