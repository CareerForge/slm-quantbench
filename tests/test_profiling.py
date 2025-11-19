
from slm_quantbench.profiling import profile_callable, tokens_per_second
import time

def _fast_fn(x):
    return x*2

def _sleep_fn(x):
    import time
    time.sleep(0.01)
    return x

def test_profile_fast_fn():
    res = profile_callable(_fast_fn, 10, repetitions=3)
    assert 'cold_latency_ms' in res
    assert res['repetitions'] == 3

def test_tokens_per_second():
    tps = tokens_per_second(50, 100.0)  # 50 tokens in 100 ms => 500 tokens/sec
    assert abs(tps - 500.0) < 1e-6

def test_profile_sleep_fn():
    res = profile_callable(_sleep_fn, 1, repetitions=2)
    assert res['cold_latency_ms'] is not None
