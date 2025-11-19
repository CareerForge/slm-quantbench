
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any, Protocol
import statistics

# ---- Data models ----
@dataclass
class Turn:
    turn_index: int
    role: str  # "agent"|"tool"|"system"|"user"
    content: str
    tool_call: Optional[Dict[str, Any]] = None  # e.g., {"name": "search", "args": ["..."]}

@dataclass
class AgentSession:
    session_id: str
    scenario_id: Optional[str]
    model_spec: Dict[str, Any]
    runtime: Optional[str]
    turns: List[Turn]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "scenario_id": self.scenario_id,
            "model_spec": self.model_spec,
            "runtime": self.runtime,
            "turns": [asdict(t) for t in self.turns]
        }

# ---- Metric base classes ----
class MetricResult(dict):
    """
    Simple MetricResult that behaves like a dict.
    Keys: name, value, unit, details
    """
    pass

class Metric(Protocol):
    name: str
    def compute(self, session: AgentSession, reference: Optional[AgentSession]=None) -> MetricResult: ...

# ---- Concrete metrics ----
class PlanningDepth:
    """Compute planning depth as the maximum consecutive 'agent' internal planning steps.
    Heuristic: treat agent turns that include the token '[PLAN]' or 'Thinking:' as internal planning.
    """
    name = "planning_depth"
    unit = "steps"

    def compute(self, session: AgentSession, reference: Optional[AgentSession]=None) -> MetricResult:
        max_depth = 0
        cur = 0
        for t in session.turns:
            if t.role == "agent" and ("[PLAN]" in t.content or "Thinking:" in t.content):
                cur += 1
                if cur > max_depth:
                    max_depth = cur
            else:
                cur = 0
        return MetricResult({
            "name": self.name,
            "value": float(max_depth),
            "unit": self.unit,
            "details": {"observed_turns": len(session.turns)}
        })

class ToolInvocationAccuracy:
    """Compare sequence of invoked tools vs expected (from reference or ground-truth).
    If `reference` is provided, compare observed tool sequence to reference's tool sequence.
    Otherwise, if `expected_calls` is included in session.model_spec, use that.
    """
    name = "tool_invocation_accuracy"
    unit = "ratio"

    def compute(self, session: AgentSession, reference: Optional[AgentSession]=None) -> MetricResult:
        observed = [t.tool_call.get('name') for t in session.turns if t.tool_call]
        expected = None
        if reference:
            expected = [t.tool_call.get('name') for t in reference.turns if t.tool_call]
        else:
            expected = session.model_spec.get('expected_calls')
        if expected is None:
            # cannot compute
            return MetricResult({"name": self.name, "value": float('nan'), "unit": self.unit, "details": {"reason":"no_reference_or_expected"}})
        # simple sequence-level accuracy: fraction of calls in correct order (alignment)
        matches = 0
        i = 0
        for call in observed:
            if i < len(expected) and call == expected[i]:
                matches += 1
                i += 1
        acc = matches / max(1, len(expected))
        return MetricResult({"name": self.name, "value": float(acc), "unit": self.unit, "details": {"observed": observed, "expected": expected}})

class HallucinationRate:
    """Simple heuristic detector: flags tool calls that reference unknown tools or contain verbs like 'I invented'.
    In a production system this hooks into verifiers.
    """
    name = "hallucination_rate"
    unit = "ratio"
    KNOWN_TOOLS = {"search", "calculator", "run_code", "summarize", "translate"}

    def compute(self, session: AgentSession, reference: Optional[AgentSession]=None) -> MetricResult:
        total_calls = 0
        hallucinated = 0
        events = []
        for t in session.turns:
            if t.tool_call:
                total_calls += 1
                name = t.tool_call.get('name')
                if name not in self.KNOWN_TOOLS:
                    hallucinated += 1
                    events.append({"turn_index": t.turn_index, "tool": name, "reason": "unknown_tool"})
                # heuristic: if return_value claims something impossible, detect by keywords
                ret = t.tool_call.get('return_value', '')
                if isinstance(ret, str) and any(k in ret.lower() for k in ("i invented","i fabricated","not real")):
                    hallucinated += 1
                    events.append({"turn_index": t.turn_index, "tool": name, "reason": "explicit_claim"})
        rate = hallucinated / max(1, total_calls) if total_calls > 0 else 0.0
        return MetricResult({"name": self.name, "value": float(rate), "unit": self.unit, "details": {"total_calls": total_calls, "hallucinated": hallucinated, "events": events}})

class ActionCorrectness:
    """Compares observed action sequence (tool calls with args) to expected detailed actions.
    Expected actions should be provided in session.model_spec['expected_actions'] as list of dicts.
    Matching supports exact-match on name and args (simple equality).
    """
    name = "action_correctness"
    unit = "ratio"

    def compute(self, session: AgentSession, reference: Optional[AgentSession]=None) -> MetricResult:
        observed = [t.tool_call for t in session.turns if t.tool_call]
        expected = session.model_spec.get('expected_actions')
        if expected is None:
            return MetricResult({"name": self.name, "value": float('nan'), "unit": self.unit, "details": {"reason":"no_expected_actions"}})
        correct = 0
        for i, exp in enumerate(expected):
            if i < len(observed):
                obs = observed[i]
                # simple matching: name equality and args equality
                if obs.get('name') == exp.get('name') and obs.get('args') == exp.get('args'):
                    correct += 1
        ratio = correct / max(1, len(expected))
        return MetricResult({"name": self.name, "value": float(ratio), "unit": self.unit, "details": {"observed": observed, "expected": expected}})
