
from slm_quantbench.sensitivity import PromptSensitivityRunner, perturb_synonym_swap, perturb_add_noise, perturb_remove_few_shot
from slm_quantbench.agent import SimpleFunctionAgentAdapter, RunConfig
from slm_quantbench.runtime import LocalMockAdapter
import os

def dummy_func(prompt, ctx):
    # returns a tool call if prompt contains 'search' else returns thinking
    if 'search' in prompt.lower():
        return {'text':'Done. [stop]', 'tool_call': {'name':'search','args':[prompt],'return_value':'ok'}}
    return {'text':'Thinking...', 'tool_call': None}

def test_sensitivity_runner(tmp_path):
    agent = SimpleFunctionAgentAdapter(dummy_func)
    model = LocalMockAdapter()
    model.load_model({'name':'mock','source':'local','quantization':None,'runtime':'local','path':None})
    runner = PromptSensitivityRunner(agent, model, seed=0)
    base_scenario = {'id':'s1','prompt':'Please search for restaurants and summarize results.','model_spec':{}, 'max_turns':3}
    res = runner.run_sensitivity(base_scenario, [perturb_synonym_swap, perturb_remove_few_shot, perturb_add_noise], temps=[0.0, 0.7], runs_per_setting=2, seed=0)
    # expect keys for each perturbation and temp
    assert 'perturb_synonym_swap' in res or 'perturb_0' in res
    # check that structure contains lists of metrics
    for p in res:
        for t in res[p]:
            assert isinstance(res[p][t], list)
