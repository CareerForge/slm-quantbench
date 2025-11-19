
import tempfile, os
from slm_quantbench.metrics import AgentSession, Turn
from slm_quantbench.viz import render_session_diff

def test_render_session_diff(tmp_path):
    # create two small sessions with slight differences
    s1_turns = [
        Turn(0,'user','Find restaurants in NYC'),
        Turn(1,'agent','[PLAN] search nearby'),
        Turn(2,'agent','Executing', tool_call={'name':'search','args':['restaurants NYC'],'return_value':'ok'}),
        Turn(3,'agent','Final answer: ...')
    ]
    s2_turns = [
        Turn(0,'user','Find restaurants in NYC'),
        Turn(1,'agent','[PLAN] search nearby'),
        Turn(2,'agent','Executing', tool_call={'name':'search','args':['restaurants NYC'],'return_value':'ok'}),
        Turn(3,'agent','Final answer: Different answer')  # different
    ]
    s1 = AgentSession(session_id='a1', scenario_id='sc', model_spec={}, runtime='mock', turns=s1_turns)
    s2 = AgentSession(session_id='a2', scenario_id='sc', model_spec={}, runtime='mock', turns=s2_turns)
    out = os.path.join(tmp_path, 'diff.html')
    path = render_session_diff(s1, s2, out)
    assert os.path.exists(path)
    # check that the diff contains the word 'Different answer'
    with open(path, 'r', encoding='utf-8') as f:
        txt = f.read()
    assert 'Different answer' in txt
