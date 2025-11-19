
from slm_quantbench.hallucination import ToolHallucinationDetector, FactHallucinationDetector, RuleVerifier, RetrievalVerifier
from slm_quantbench.metrics import AgentSession, Turn

def test_tool_hallucination_detector():
    turns = [
        Turn(0, 'user', 'Start'),
        Turn(1, 'agent', 'call tool', tool_call={'name':'search','args':['x'],'return_value':'ok'}),
        Turn(2, 'agent', 'call tool', tool_call={'name':'made_up_tool','args':[],'return_value':'I invented this result'}),
    ]
    s = AgentSession(session_id='t1', scenario_id='sc', model_spec={}, runtime='mock', turns=turns)
    det = ToolHallucinationDetector()
    events = det.detect(s)
    assert any(e.type == 'tool' for e in events)
    assert any('unknown_tool' in e.evidence.get('reason','') or 'return_claims_invented' in e.evidence.get('reason','') for e in events)

def test_fact_hallucination_detector_rule_verifier():
    turns = [
        Turn(0, 'user', 'Q'),
        Turn(1, 'agent', 'Paris is the capital of France. I invented this.'),
    ]
    s = AgentSession(session_id='t2', scenario_id='sc', model_spec={}, runtime='mock', turns=turns)
    fd = FactHallucinationDetector(verifier=RuleVerifier())
    events = fd.detect(s)
    assert any(e.type == 'fact' for e in events)

def test_fact_hallucination_detector_retrieval():
    turns = [
        Turn(0, 'user', 'Q'),
        Turn(1, 'agent', 'The moon is a planet.'),
    ]
    s = AgentSession(session_id='t3', scenario_id='sc', model_spec={}, runtime='mock', turns=turns)
    fd = FactHallucinationDetector(verifier=RetrievalVerifier(kb={'moon':\"earth's satellite\"}))
    events = fd.detect(s)
    assert any(e.type == 'fact' for e in events)
