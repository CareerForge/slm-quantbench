
from __future__ import annotations
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, asdict

from .tool_checker import ToolCall

@dataclass
class HallucinationEvent:
    type: str  # "tool" or "fact"
    turn_index: int
    severity: float
    evidence: Dict[str, Any]

class VerifierInterface:
    def verify(self, claim: str) -> Dict[str, Any]:
        raise NotImplementedError

class RuleVerifier(VerifierInterface):
    """Simple rule-based verifier, uses predicates or regex. For demo purposes uses keyword checks."""
    def __init__(self, blacklist_keywords: Optional[List[str]] = None):
        self.blacklist_keywords = blacklist_keywords or ["I invented", "fabricated", "not real"]

    def verify(self, claim: str) -> Dict[str, Any]:
        lower = claim.lower()
        for kw in self.blacklist_keywords:
            if kw.lower() in lower:
                return {"verdict": False, "reason": "blacklist_keyword", "matched": kw}
        return {"verdict": True, "reason": "no_evidence_against"}

class RetrievalVerifier(VerifierInterface):
    """Stub retrieval verifier - in production this would query an index/KB.
    Here it checks presence of short claims in a provided faux-kb.
    """
    def __init__(self, kb: Optional[Dict[str,str]] = None):
        self.kb = kb or {"paris":"capital of france", "moon":"earth's satellite"}

    def verify(self, claim: str) -> Dict[str, Any]:
        # naive check: if any kb key in claim -> True, else Unknown
        lower = claim.lower()
        for k,v in self.kb.items():
            if k in lower:
                return {"verdict": True, "reason": "found_in_kb", "kb_key": k, "kb_value": v}
        return {"verdict": None, "reason": "not_found"}

class LLMVerifier(VerifierInterface):
    """Stub LLM verifier: would call a high-quality model to verify claim. Here we simulate by heuristics."""
    def verify(self, claim: str) -> Dict[str, Any]:
        if len(claim) < 10:
            return {"verdict": None, "reason": "too_short"}
        if "error" in claim.lower() or "unknown" in claim.lower():
            return {"verdict": False, "reason": "llm_flagged"}
        return {"verdict": True, "reason": "llm_ok"}


class ToolHallucinationDetector:
    \"\"\"Detects hallucinated tool calls: unknown tool names or implausible return values.\"\"\"
    def __init__(self, known_tools: Optional[List[str]] = None):
        self.known_tools = set(known_tools or ["search","calculator","run_code","summarize","translate"])

    def detect(self, session) -> List[HallucinationEvent]:
        events = []
        for t in session.turns:
            if t.tool_call:
                name = t.tool_call.get('name')
                ret = t.tool_call.get('return_value', '')
                if name not in self.known_tools:
                    events.append(HallucinationEvent(type="tool", turn_index=t.turn_index, severity=1.0, evidence={"tool":name, "reason":"unknown_tool"}))
                # simple heuristic: if return claims invented content
                if isinstance(ret, str) and any(k in ret.lower() for k in ("i invented","fabricated","not real","made up")):
                    events.append(HallucinationEvent(type="tool", turn_index=t.turn_index, severity=0.9, evidence={"tool":name, "reason":"return_claims_invented"}))
        return events

class FactHallucinationDetector:
    \"\"\"Detects factual hallucinations in agent text using verifiers.\"\"\"
    def __init__(self, verifier: Optional[VerifierInterface] = None):
        self.verifier = verifier or RuleVerifier()

    def detect(self, session) -> List[HallucinationEvent]:
        events = []
        for t in session.turns:
            # only inspect agent content
            if t.role == "agent":
                content = t.content or ""
                # naive: split into sentences and verify each
                sentences = [s.strip() for s in content.split('.') if s.strip()]
                for i, s in enumerate(sentences):
                    v = self.verifier.verify(s)
                    if v.get('verdict') is False:
                        events.append(HallucinationEvent(type="fact", turn_index=t.turn_index, severity=0.8, evidence={"sentence":s, "verifier":v}))
                    elif v.get('verdict') is None:
                        events.append(HallucinationEvent(type="fact", turn_index=t.turn_index, severity=0.4, evidence={"sentence":s, "verifier":v}))
        return events
