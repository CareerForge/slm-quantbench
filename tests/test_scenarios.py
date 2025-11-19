
from slm_quantbench.scenarios import load_scenarios_from_jsonl, load_scenarios_from_dir, filter_scenarios
import os

def test_load_jsonl(tmp_path):
    # use the bundled benchmarks dir
    here = os.path.join(os.path.dirname(__file__), '..', 'benchmarks', 'scenarios')
    scenarios = load_scenarios_from_dir(here)
    assert len(scenarios) > 0
    # filter by tag
    planning = filter_scenarios(scenarios, tag='planning')
    assert any('planning' in s.metadata.get('tags', []) for s in planning)
