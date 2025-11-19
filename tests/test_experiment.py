
import os, json, shutil, tempfile
from slm_quantbench.experiment import ExperimentRunner

def test_run_from_dict(tmp_path):
    cfg = {
        "experiment": {"id":"exp_test"},
        "random_seed": 123,
        "models": [{"name":"mock-model","source":"local","quantization":None,"runtime":"local","path":None}],
        "agents": [{"type":"simple-fn"}],
        "scenarios": [{"id":"s1","prompt":"Find restaurants in NYC","model_spec":{}}],
        "runs": {"repetitions": 1, "max_turns": 3}
    }
    er = ExperimentRunner(base_output=str(tmp_path))
    result = er.run_from_dict(cfg)
    assert os.path.exists(result.output_dir)
    # check manifest and sessions/metrics created
    assert os.path.exists(os.path.join(result.output_dir, 'manifest.json'))
    assert os.path.isdir(os.path.join(result.output_dir, 'sessions'))
    assert os.path.isdir(os.path.join(result.output_dir, 'metrics'))
