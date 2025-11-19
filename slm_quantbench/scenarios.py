
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Iterable
import json
import os

@dataclass
class Scenario:
    id: str
    prompt: str
    model_spec: Dict[str, Any]
    metadata: Dict[str, Any]

def load_scenarios_from_jsonl(path: str) -> List[Scenario]:
    scenarios = []
    with open(path, 'r', encoding='utf-8') as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            scenarios.append(Scenario(id=obj.get('id'), prompt=obj.get('prompt'), model_spec=obj.get('model_spec', {}), metadata=obj.get('metadata', {})))
    return scenarios

def load_scenarios_from_dir(directory: str) -> List[Scenario]:
    scenarios = []
    for fn in sorted(os.listdir(directory)):
        if fn.endswith('.jsonl') or fn.endswith('.json'):
            scenarios.extend(load_scenarios_from_jsonl(os.path.join(directory, fn)))
    return scenarios

def filter_scenarios(scenarios: Iterable[Scenario], tag: Optional[str] = None, min_difficulty: Optional[int] = None) -> List[Scenario]:
    out = []
    for s in scenarios:
        tags = s.metadata.get('tags', [])
        diff = s.metadata.get('difficulty', 1)
        if tag and tag not in tags:
            continue
        if min_difficulty and diff < min_difficulty:
            continue
        out.append(s)
    return out
