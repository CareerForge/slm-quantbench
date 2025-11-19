
from __future__ import annotations
import time
import psutil
from typing import Callable, Any, Dict, Optional
import os

try:
    import pynvml  # type: ignore
    NVML_AVAILABLE = True
    pynvml.nvmlInit()
except Exception:
    NVML_AVAILABLE = False

def _get_gpu_memory_info() -> Dict[str, int]:
    if not NVML_AVAILABLE:
        return {"gpu_count": 0, "total_mb": 0, "used_mb": 0}
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return {"gpu_count": 1, "total_mb": int(mem.total / 1024**2), "used_mb": int(mem.used / 1024**2)}
    except Exception:
        return {"gpu_count": 0, "total_mb": 0, "used_mb": 0}

def profile_callable(fn: Callable[..., Any], *args, repetitions: int = 3, **kwargs) -> Dict[str, Any]:
    \"\"\"Profile a callable by measuring cold and steady latencies, CPU/RAM, and GPU memory if available.
    Returns a dict with metrics.
    \"\"\"
    timings = []
    rss_samples = []
    gpu_samples = []
    proc = psutil.Process(os.getpid())
    # warm-up once
    try:
        fn(*args, **kwargs)
    except Exception:
        # ignore errors in warmup; still attempt measurement
        pass
    for i in range(repetitions):
        t0 = time.time()
        try:
            _ = fn(*args, **kwargs)
        except Exception:
            # swallow exceptions during profiling run to still measure time/memory
            pass
        elapsed = (time.time() - t0) * 1000.0
        timings.append(elapsed)
        rss_samples.append(proc.memory_info().rss / 1024**2)  # MB
        gpu_samples.append(_get_gpu_memory_info().get('used_mb', 0))
    cold = timings[0] if timings else None
    steady = sum(timings[1:], 0.0) / max(1, len(timings)-1) if len(timings)>1 else (timings[0] if timings else None)
    avg_rss = sum(rss_samples)/max(1,len(rss_samples)) if rss_samples else None
    avg_gpu = sum(gpu_samples)/max(1,len(gpu_samples)) if gpu_samples else None
    return {
        "cold_latency_ms": cold,
        "steady_latency_ms": steady,
        "latencies_ms": timings,
        "avg_rss_mb": avg_rss,
        "gpu_used_mb": avg_gpu,
        "gpu_info": _get_gpu_memory_info(),
        "repetitions": repetitions
    }

def tokens_per_second(tokens: int, elapsed_ms: float) -> float:
    if elapsed_ms <= 0:
        return float('inf')
    return tokens / (elapsed_ms/1000.0)
