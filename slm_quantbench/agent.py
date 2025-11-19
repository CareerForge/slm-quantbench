
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, asdict
import time

from .runtime import RuntimeAdapter, GenerationResult
from .metrics import AgentSession, Turn

@dataclass
class RunConfig:
    max_turns: int = 20
    temperature: float = 0.0
    max_tokens: int = 128
    stop_tokens: Optional[List[str]] = None

class AgentAdapter(ABC):
    name: str = "base-agent"

    @abstractmethod
    def run(self, model: RuntimeAdapter, scenario: Dict[str, Any], run_config: RunConfig) -> AgentSession:
        raise NotImplementedError

# Simple function-based agent for testing & prototyping
class SimpleFunctionAgentAdapter(AgentAdapter):
    name = "simple-fn"

    def __init__(self, func: Callable[[str, Dict[str,Any]], GenerationResult]):
        \"\"\"func(prompt, context) -> GenerationResult\"\"\"
        self.func = func

    def run(self, model: RuntimeAdapter, scenario: Dict[str, Any], run_config: RunConfig) -> AgentSession:
        session_id = scenario.get('id', 'session_' + str(int(time.time()*1000)))
        turns: List[Turn] = []
        # initial user prompt
        user_prompt = scenario.get('prompt', '')
        turns.append(Turn(0, 'user', user_prompt))
        # simple loop: call func with prompt and accumulate until stop or max_turns
        for i in range(1, run_config.max_turns+1):
            prompt = user_prompt if i == 1 else turns[-1].content
            gen = self.func(prompt, {"scenario": scenario, "turn": i})
            # append agent turn
            turns.append(Turn(i, 'agent', gen["text"], tool_call=gen.get("tool_call") if isinstance(gen, dict) else None))
            # stop if generator returned stop token
            if run_config.stop_tokens and any(tok in gen["text"] for tok in run_config.stop_tokens):
                break
        session = AgentSession(session_id=session_id, scenario_id=scenario.get('id'), model_spec=scenario.get('model_spec', {}), runtime=None, turns=turns)
        return session

# LangChain adapter (stub/wrapper)
class LangChainAdapter(AgentAdapter):
    name = "langchain"

    def __init__(self, lc_chain=None):
        \"\"\"If lc_chain is provided it will be used; otherwise the adapter checks for langchain import.\"\"\"
        self.lc_chain = lc_chain
        self._available = None

    def _check_availability(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import langchain  # type: ignore
            self._available = True
        except Exception:
            self._available = False
        return self._available

    def run(self, model: RuntimeAdapter, scenario: Dict[str, Any], run_config: RunConfig) -> AgentSession:
        # If a chain object is provided, call it; otherwise, provide a helpful error or stub.
        session_id = scenario.get('id', 'session_' + str(int(time.time()*1000)))
        turns: List[Turn] = []
        user_prompt = scenario.get('prompt', '')
        turns.append(Turn(0, 'user', user_prompt))
        if self.lc_chain:
            # run the chain and capture intermediate steps if possible
            try:
                output = self.lc_chain.run(user_prompt)
                turns.append(Turn(1, 'agent', str(output)))
            except Exception as e:
                turns.append(Turn(1, 'agent', f'[langchain-run-error] {e}'))
        else:
            if not self._check_availability():
                turns.append(Turn(1, 'agent', '[langchain not installed]'))
            else:
                # LangChain available but no chain provided — user must supply a chain object
                turns.append(Turn(1, 'agent', '[langchain available but no chain provided]'))
        session = AgentSession(session_id=session_id, scenario_id=scenario.get('id'), model_spec=scenario.get('model_spec', {}), runtime='langchain', turns=turns)
        return session

# AutoGen adapter (stub)
class AutoGenAdapter(AgentAdapter):
    name = "autogen"

    def __init__(self):
        self._available = None

    def _check_availability(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import autogen  # type: ignore
            self._available = True
        except Exception:
            self._available = False
        return self._available

    def run(self, model: RuntimeAdapter, scenario: Dict[str, Any], run_config: RunConfig) -> AgentSession:
        session_id = scenario.get('id', 'session_' + str(int(time.time()*1000)))
        turns = [Turn(0, 'user', scenario.get('prompt',''))]
        if not self._check_availability():
            turns.append(Turn(1, 'agent', '[autogen not installed]'))
        else:
            turns.append(Turn(1, 'agent', '[autogen adapter placeholder]'))
        session = AgentSession(session_id=session_id, scenario_id=scenario.get('id'), model_spec=scenario.get('model_spec', {}), runtime='autogen', turns=turns)
        return session
