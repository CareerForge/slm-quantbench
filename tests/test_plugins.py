
from slm_quantbench.plugins import register_metric, get_metric, list_metrics, register_runtime, get_runtime, list_runtimes, register_toolchecker, get_toolchecker, list_toolcheckers

def test_metric_registration():
    @register_metric("test_metric_x")
    class TestMetric:
        pass
    assert "test_metric_x" in list_metrics()
    assert get_metric("test_metric_x") is TestMetric

def test_runtime_registration():
    @register_runtime("test_runtime_x")
    def runtime_factory():
        return "ok"
    assert "test_runtime_x" in list_runtimes()
    assert get_runtime("test_runtime_x") is runtime_factory

def test_toolchecker_registration():
    @register_toolchecker("test_tool_x")
    def tool_check_fn():
        return True
    assert "test_tool_x" in list_toolcheckers()
    assert get_toolchecker("test_tool_x") is tool_check_fn
