
from slm_quantbench.agent import SimpleFunctionAgentAdapter, LangChainAdapter, AutoGenAdapter, RunConfig
from slm_quantbench.runtime import LocalMockAdapter

def dummy_func(prompt, ctx):
    # simple deterministic generator that returns a tool_call on second turn
    if ctx["turn"] == 1:
        return {"text": "Thinking...", "tool_call": None}
    else:
        return {"text": "Done. [stop]", "tool_call": {"name":"search","args":[prompt],"return_value":"ok"}}

def test_simple_function_agent():
    adapter = SimpleFunctionAgentAdapter(dummy_func)
    model = LocalMockAdapter()
    model.load_model({"name":"mock","source":"local","quantization":None,"runtime":"local","path":None})
    session = adapter.run(model, {"id":"s1","prompt":"Find X","model_spec":{}}, RunConfig(max_turns=3, stop_tokens=["[stop]"]))
    assert len(session.turns) >= 2
    # last turn should include tool_call
    assert session.turns[-1].tool_call is not None

def test_langchain_adapter_stub():
    adapter = LangChainAdapter()
    model = LocalMockAdapter()
    session = adapter.run(model, {"id":"s2","prompt":"Hello"}, RunConfig())
    assert session.turns[0].role == "user"
    assert "langchain" in session.runtime or session.turns[1].content.startswith('[')

def test_autogen_adapter_stub():
    adapter = AutoGenAdapter()
    model = LocalMockAdapter()
    session = adapter.run(model, {"id":"s3","prompt":"Hi"}, RunConfig())
    assert session.turns[0].role == "user"
