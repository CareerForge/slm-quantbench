
import pytest
from slm_quantbench.metrics import AgentSession, Turn, PlanningDepth, ToolInvocationAccuracy, HallucinationRate, ActionCorrectness

def _minimal_session():
    turns = [
        Turn(0, 'user', 'Start'),
        Turn(1, 'agent', '[PLAN] think 1'),
        Turn(2, 'agent', '[PLAN] think 2'),
        Turn(3, 'agent', 'do it', tool_call={'name':'search','args':['x'],'return_value':'ok'}),
    ]
    s = AgentSession(session_id='t1', scenario_id='sc', model_spec={'expected_calls':['search'], 'expected_actions':[{'name':'search','args':['x']}]}, runtime='mock', turns=turns)
    return s

def test_planning_depth():
    s = _minimal_session()
    r = PlanningDepth().compute(s)
    assert r['value'] == 2.0

def test_tool_invocation_accuracy():
    s = _minimal_session()
    r = ToolInvocationAccuracy().compute(s)
    assert pytest.approx(r['value'], rel=1e-6) == 1.0

def test_action_correctness():
    s = _minimal_session()
    r = ActionCorrectness().compute(s)
    assert pytest.approx(r['value'], rel=1e-6) == 1.0

def test_hallucination_rate_no_halluc():
    s = _minimal_session()
    r = HallucinationRate().compute(s)
    assert r['value'] == 0.0
