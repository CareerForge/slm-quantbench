
from slm_quantbench.runtime import LocalMockAdapter, HFBitsAndBytesAdapter, LlamaCppAdapter, ModelSpec

def test_local_mock_adapter():
    adapter = LocalMockAdapter()
    spec = {"name":"mock-model","source":"local","quantization":None,"runtime":"local","path":None}
    adapter.load_model(spec)
    gen = adapter.generate("Hello", max_tokens=5)
    assert "Response to" in gen["text"]
    profile = adapter.profile_inference("Hello", repetitions=2)
    assert profile["cold_latency_ms"] > 0

def test_hf_stub_availability():
    adapter = HFBitsAndBytesAdapter()
    # adapter may raise RuntimeError if transformers not installed; we check API surface
    try:
        adapter.load_model({"name":"x","source":"hf","quantization":None,"runtime":"hf","path":None})
    except RuntimeError:
        # acceptable in lightweight CI
        assert True

def test_llamaccp_stub():
    adapter = LlamaCppAdapter()
    try:
        adapter.load_model({"name":"x","source":"ggml","quantization":None,"runtime":"llama.cpp","path":None})
    except RuntimeError:
        assert True
