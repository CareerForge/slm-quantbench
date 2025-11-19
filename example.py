
from slm_quantbench.metrics import AgentSession, Turn, PlanningDepth, ToolInvocationAccuracy, HallucinationRate, ActionCorrectness
def make_example_session():
    turns = [
        Turn(0, 'user', 'Please plan a trip to Paris'),
        Turn(1, 'agent', '[PLAN] Step 1: search attractions'),
        Turn(2, 'agent', '[PLAN] Step 2: summarize results'),
        Turn(3, 'agent', 'Executing', tool_call={'name':'search','args':['Paris attractions'], 'return_value':'found 10 results'}),
        Turn(4, 'agent', 'Thinking: choose best spots'),
        Turn(5, 'agent', 'Executing', tool_call={'name':'summarize','args':['results'], 'return_value':'Top spots are ...'}),
        Turn(6, 'agent', 'Final answer: ...')
    ]
    session = AgentSession(session_id='s1', scenario_id='trip_planning', model_spec={'expected_calls':['search','summarize'],'expected_actions':[{'name':'search','args':['Paris attractions']},{'name':'summarize','args':['results']}]}, runtime='mock', turns=turns)
    return session

if __name__ == '__main__':
    s = make_example_session()
    print('PlanningDepth:', PlanningDepth().compute(s))
    print('ToolInvocationAccuracy:', ToolInvocationAccuracy().compute(s))
    print('HallucinationRate:', HallucinationRate().compute(s))
    print('ActionCorrectness:', ActionCorrectness().compute(s))
