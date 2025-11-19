
from __future__ import annotations
from typing import Callable, Dict, Any, List, Type
import importlib
import pkgutil
import entrypoints as _entrypoints  # optional; handled gracefully

# Simple in-memory registries
_METRIC_REGISTRY: Dict[str, Callable[..., Any]] = {}
_RUNTIME_REGISTRY: Dict[str, Callable[..., Any]] = {}
_TOOLCHECKER_REGISTRY: Dict[str, Callable[..., Any]] = {}

def register_metric(name: str):
    def _decorator(fn_or_cls):
        _METRIC_REGISTRY[name] = fn_or_cls
        return fn_or_cls
    return _decorator

def register_runtime(name: str):
    def _decorator(fn_or_cls):
        _RUNTIME_REGISTRY[name] = fn_or_cls
        return fn_or_cls
    return _decorator

def register_toolchecker(name: str):
    def _decorator(fn_or_cls):
        _TOOLCHECKER_REGISTRY[name] = fn_or_cls
        return fn_or_cls
    return _decorator

def get_metric(name: str):
    return _METRIC_REGISTRY.get(name)

def get_runtime(name: str):
    return _RUNTIME_REGISTRY.get(name)

def get_toolchecker(name: str):
    return _TOOLCHECKER_REGISTRY.get(name)

def list_metrics() -> List[str]:
    return list(_METRIC_REGISTRY.keys())

def list_runtimes() -> List[str]:
    return list(_RUNTIME_REGISTRY.keys())

def list_toolcheckers() -> List[str]:
    return list(_TOOLCHECKER_REGISTRY.keys())

# Entry-point based discovery (best-effort; optional)
def discover_entrypoint_plugins(group: str):
    \"\"\"Discover plugins via entry points using 'entrypoints' package if available.
    Group names could be 'slm_quantbench.metrics', 'slm_quantbench.runtimes', etc.
    \"\"\"
    try:
        eps = _entrypoints.get_group_all(group)
    except Exception:
        return []
    loaded = []
    for ep in eps:
        try:
            obj = ep.load()
            # try to register based on type
            if group.endswith('metrics'):
                _METRIC_REGISTRY[ep.name] = obj
            elif group.endswith('runtimes'):
                _RUNTIME_REGISTRY[ep.name] = obj
            elif group.endswith('toolcheckers'):
                _TOOLCHECKER_REGISTRY[ep.name] = obj
            loaded.append(ep.name)
        except Exception:
            continue
    return loaded
