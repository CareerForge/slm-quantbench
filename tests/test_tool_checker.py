
from slm_quantbench.tool_checker import ToolChecker, ToolCall, ExpectedToolCall

def test_exact_match():
    obs = [ToolCall(name='search', args=['Paris'], turn_index=3)]
    exp = [ExpectedToolCall(name='search', args=['Paris'])]
    tc = ToolChecker()
    res = tc.check(obs, exp, mode='exact')
    assert res.num_correct == 1
    assert res.precision == 1.0
    assert res.recall == 1.0

def test_fuzzy_match():
    obs = [ToolCall(name='search', args=['paris attractions'], turn_index=3)]
    exp = [ExpectedToolCall(name='search', args=['Paris attractions'])]
    tc = ToolChecker(fuzzy_threshold=0.7)
    res = tc.check(obs, exp, mode='fuzzy')
    assert res.num_correct == 1

def test_mismatch():
    obs = [ToolCall(name='translate', args=['hello'], turn_index=2)]
    exp = [ExpectedToolCall(name='search', args=['query'])]
    tc = ToolChecker()
    res = tc.check(obs, exp, mode='exact')
    assert res.num_correct == 0
