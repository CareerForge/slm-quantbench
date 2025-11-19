
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import difflib

@dataclass
class ToolCall:
    name: str
    args: List[Any]
    kwargs: Optional[Dict[str, Any]] = None
    return_value: Optional[Any] = None
    turn_index: Optional[int] = None

@dataclass
class ExpectedToolCall:
    name: str
    args: Optional[List[Any]] = None
    kwargs: Optional[Dict[str, Any]] = None

@dataclass
class ToolCheckResult:
    num_expected: int
    num_observed: int
    num_correct: int
    precision: float
    recall: float
    details: List[Dict[str, Any]]

class ToolChecker:
    \"\"\"Checks observed tool calls against expected tool calls using several strategies.\"\"\"

    def __init__(self, fuzzy_threshold: float = 0.8):
        self.fuzzy_threshold = fuzzy_threshold

    def extract_from_session(self, session) -> List[ToolCall]:
        # Session is expected to have .turns, where turn.tool_call is a dict
        calls = []
        for t in session.turns:
            if t.tool_call:
                tc = t.tool_call
                calls.append(ToolCall(name=tc.get('name'), args=tc.get('args', []), kwargs=tc.get('kwargs'), return_value=tc.get('return_value'), turn_index=t.turn_index))
        return calls

    def _exact_match(self, observed: ToolCall, expected: ExpectedToolCall) -> bool:
        if observed.name != expected.name:
            return False
        # exact match on args if provided
        if expected.args is not None:
            return observed.args == expected.args
        return True

    def _fuzzy_match(self, observed: ToolCall, expected: ExpectedToolCall) -> float:
        # compute name similarity and args similarity (joined strings)
        name_sim = difflib.SequenceMatcher(None, observed.name, expected.name).ratio()
        obs_args = ' '.join(str(a) for a in (observed.args or []))
        exp_args = ' '.join(str(a) for a in (expected.args or []))
        args_sim = difflib.SequenceMatcher(None, obs_args, exp_args).ratio()
        # weighted average (more weight to name)
        return 0.7 * name_sim + 0.3 * args_sim

    def check(self, observed_calls: List[ToolCall], expected_calls: List[ExpectedToolCall], mode: str = 'exact') -> ToolCheckResult:
        num_expected = len(expected_calls)
        num_observed = len(observed_calls)
        correct = 0
        details = []
        # simple alignment algorithm: iterate expected and try to match in order
        j = 0
        for i, exp in enumerate(expected_calls):
            matched = False
            matched_obs = None
            while j < len(observed_calls):
                obs = observed_calls[j]
                if mode == 'exact':
                    ok = self._exact_match(obs, exp)
                    score = 1.0 if ok else 0.0
                else:
                    score = self._fuzzy_match(obs, exp)
                    ok = score >= self.fuzzy_threshold
                details.append({'expected_index': i, 'expected': asdict(exp), 'observed_index': j, 'observed': asdict(obs), 'match_score': score, 'matched': ok})
                j += 1
                if ok:
                    matched = True
                    matched_obs = obs
                    break
            if matched:
                correct += 1
        precision = correct / max(1, num_observed)
        recall = correct / max(1, num_expected)
        return ToolCheckResult(num_expected=num_expected, num_observed=num_observed, num_correct=correct, precision=precision, recall=recall, details=details)
