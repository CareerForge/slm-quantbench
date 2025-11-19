
from __future__ import annotations
import os
import json
import time
import random
import datetime
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
try:
    import yaml  # type: ignore
    YAML_AVAILABLE = True
except Exception:
    YAML_AVAILABLE = False

from .runtime import RuntimeAdapter, LocalMockAdapter, ModelSpec
from .agent import AgentAdapter, SimpleFunctionAgentAdapter, RunConfig
from .metrics import PlanningDepth, ToolInvocationAccuracy, HallucinationRate, ActionCorrectness, AgentSession

@dataclass
class ExperimentResult:
    experiment_id: str
    output_dir: str
    manifest: Dict[str, Any]

class ExperimentRunner:
    \"\"\"Run experiments from a YAML or JSON config or a Python dict for reproducible runs.\"\"\"
    def __init__(self, base_output: str = \"./experiments\"):
        self.base_output = base_output
        os.makedirs(self.base_output, exist_ok=True)

    def load_config(self, path: str) -> Dict[str, Any]:
        if path.endswith('.yaml') or path.endswith('.yml'):
            if not YAML_AVAILABLE:
                raise RuntimeError(\"PyYAML not available; install pyyaml to load YAML config files.\")
            with open(path, 'r') as f:
                cfg = yaml.safe_load(f)
            return cfg
        else:
            with open(path, 'r') as f:
                return json.load(f)

    def run_from_dict(self, config: Dict[str, Any]) -> ExperimentResult:
        # set seed
        seed = config.get('random_seed', 42)
        random.seed(seed)
        try:
            import numpy as np  # type: ignore
            np.random.seed(seed)
        except Exception:
            pass

        exp_id = config.get('experiment', {}).get('id') or f\"exp_{int(time.time())}\"
        ts = datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
        outdir = os.path.join(self.base_output, f\"{exp_id}_{ts}\")
        os.makedirs(outdir, exist_ok=True)
        sessions_dir = os.path.join(outdir, 'sessions')
        metrics_dir = os.path.join(outdir, 'metrics')
        os.makedirs(sessions_dir, exist_ok=True)
        os.makedirs(metrics_dir, exist_ok=True)

        manifest = {
            'experiment_id': exp_id,
            'seed': seed,
            'config': config,
            'started_at': ts,
            'runs': []
        }

        # load models (simple support: only local-mock supported by default)
        models = config.get('models', [])
        adapters = {}
        for m in models:
            spec = m
            runtime = spec.get('runtime', 'local')
            # for MVP use LocalMockAdapter for all runtimes unless specified
            adapter = LocalMockAdapter()
            adapter.load_model(spec)
            adapters[spec.get('name')] = adapter

        # scenarios: list of scenario dicts or path to jsonl file
        scenarios = config.get('scenarios', [])
        # if scenarios is a path string, load jsonl
        loaded_scenarios = []
        for s in scenarios:
            if isinstance(s, str) and os.path.exists(s):
                # try to load jsonl or json
                with open(s, 'r') as f:
                    try:
                        # treat as json lines
                        for l in f:
                            l = l.strip()
                            if not l:
                                continue
                            loaded_scenarios.append(json.loads(l))
                    except Exception:
                        f.seek(0)
                        loaded_scenarios = json.load(f)
            elif isinstance(s, dict):
                loaded_scenarios.append(s)
        if not loaded_scenarios:
            raise RuntimeError('No scenarios provided or loaded.')

        # agents config
        agents_cfg = config.get('agents', [])
        # for MVP support simple function agent only
        agent_adapters = []
        for a in agents_cfg:
            if a.get('type') == 'simple-fn' or a.get('type') is None:
                # use a simple echo function that returns done on second turn
                def _fn(prompt, ctx):
                    if ctx['turn'] == 1:
                        return {'text': 'Thinking...', 'tool_call': None}
                    else:
                        return {'text': 'Done. [stop]', 'tool_call': {'name':'search','args':[prompt],'return_value':'ok'}}
                agent_adapters.append(SimpleFunctionAgentAdapter(_fn))
            elif a.get('type') == 'langchain':
                agent_adapters.append(SimpleFunctionAgentAdapter(lambda p,ctx: {'text':'[langchain placeholder]','tool_call':None}))
            else:
                agent_adapters.append(SimpleFunctionAgentAdapter(lambda p,ctx: {'text':'[unknown agent type]','tool_call':None}))

        # run experiments: for each model, each agent, each scenario, repeat
        repetitions = config.get('runs', {}).get('repetitions', 1)
        run_idx = 0
        for model_name, adapter in adapters.items():
            for agent in agent_adapters:
                for scenario in loaded_scenarios:
                    for rep in range(repetitions):
                        run_idx += 1
                        run_meta = {'model': model_name, 'agent': agent.name, 'scenario': scenario.get('id'), 'rep': rep}
                        manifest['runs'].append(run_meta)
                        # run agent
                        run_config = RunConfig(max_turns=config.get('runs', {}).get('max_turns', 10), stop_tokens=['[stop]'])
                        session = agent.run(adapter, scenario, run_config)
                        # save session as ndjson (single json per file)
                        sid = session.session_id
                        session_path = os.path.join(sessions_dir, f\"{sid}.json\")
                        with open(session_path, 'w') as f:
                            json.dump(session.to_dict(), f, indent=2)
                        # compute metrics
                        metrics = {}
                        metrics_objs = [PlanningDepth(), ToolInvocationAccuracy(), HallucinationRate(), ActionCorrectness()]
                        for m in metrics_objs:
                            try:
                                res = m.compute(session)
                                metrics[m.name] = res
                                # save per-metric file
                                with open(os.path.join(metrics_dir, f\"{sid}__{m.name}.json\"), 'w') as mf:
                                    json.dump(res, mf, indent=2)
                            except Exception as e:
                                metrics[m.name] = {'error': str(e)}
                        # append to manifest
                        run_meta['session_file'] = os.path.relpath(session_path, outdir)
                        run_meta['metrics'] = {k:v for k,v in metrics.items()}
        manifest['completed_at'] = datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
        # write manifest
        manifest_path = os.path.join(outdir, 'manifest.json')
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        return ExperimentResult(experiment_id=exp_id, output_dir=outdir, manifest=manifest)
