
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Optional, List, TypedDict
import time
import os

@dataclass
class ModelSpec(TypedDict):
    name: str
    source: str  # "hf", "local", "ggml", etc.
    quantization: Optional[Dict[str,Any]]
    runtime: Optional[str]
    path: Optional[str]

@dataclass
class GenerationResult(TypedDict):
    text: str
    tokens: Optional[List[int]]
    logprobs: Optional[Any]

@dataclass
class ProfileResult(TypedDict):
    cold_latency_ms: float
    steady_latency_ms: float
    peak_memory_mb: Optional[float]
    tokens_per_sec: Optional[float]

class RuntimeAdapter(ABC):
    \"\"\"Abstract runtime adapter interface.\"\"\"
    name: str = "base"

    @abstractmethod
    def load_model(self, model_spec: ModelSpec) -> None:
        raise NotImplementedError

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0, **kwargs) -> GenerationResult:
        raise NotImplementedError

    @abstractmethod
    def get_logits(self, prompt: str) -> Any:
        raise NotImplementedError

    @abstractmethod
    def profile_inference(self, prompt: str, repetitions: int = 3) -> ProfileResult:
        raise NotImplementedError

# ------------------ Mock adapter ------------------
class LocalMockAdapter(RuntimeAdapter):
    name = "local-mock"

    def __init__(self):
        self.model_spec = None

    def load_model(self, model_spec: ModelSpec) -> None:
        # lightweight mock: store spec for provenance
        self.model_spec = model_spec

    def generate(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0, **kwargs) -> GenerationResult:
        # deterministic simple echo-ish response to make tests predictable
        out = f\"[mocked model '{self.model_spec.get('name') if self.model_spec else 'unknown'}'] Response to: {prompt[:200]}\"
        tokens = [len(prompt)]  # dummy tokenization
        return GenerationResult(text=out, tokens=tokens, logprobs=None)

    def get_logits(self, prompt: str) -> Any:
        # return a tiny fake logits structure
        return {\"tokens\": [0,1,2], \"logits\": [[0.1,0.9],[0.2,0.8]]}

    def profile_inference(self, prompt: str, repetitions: int = 3) -> ProfileResult:
        # simulate timings
        times = []
        for i in range(repetitions):
            t0 = time.time()
            _ = self.generate(prompt, max_tokens=4)
            times.append((time.time()-t0)*1000.0)
        cold = times[0]
        steady = sum(times[1:])/(len(times)-1) if len(times)>1 else times[0]
        return ProfileResult(cold_latency_ms=cold, steady_latency_ms=steady, peak_memory_mb=10.0, tokens_per_sec=100.0)

# ------------------ HuggingFace + BitsAndBytes adapter (stub) ------------------
class HFBitsAndBytesAdapter(RuntimeAdapter):
    name = "hf-bitsandbytes"

    def __init__(self):
        self.model_spec = None
        self.model = None
        self.tokenizer = None
        # lazy imports
        self._available = None

    def _check_availability(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import transformers  # type: ignore
            # bitsandbytes optional; we don't require it here but many HF quant flows use it
            self._available = True
        except Exception:
            self._available = False
        return self._available

    def load_model(self, model_spec: ModelSpec) -> None:
        if not self._check_availability():
            raise RuntimeError(\"transformers not available in this environment. Install 'transformers' to use HFBitsAndBytesAdapter.\")
        import transformers  # type: ignore
        # Minimal safe load: from_pretrained with device_map='auto' if available.
        # For QA environment we avoid heavy downloads; encourage users to provide local path.
        self.model_spec = model_spec
        # Defer heavy loading to user; here we just set placeholders.
        self.model = None
        self.tokenizer = None

    def generate(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0, **kwargs) -> GenerationResult:
        if self.model is None:
            # fallback to simple echo
            return GenerationResult(text=f\"[hf-bnb stub] {prompt}\", tokens=None, logprobs=None)
        # Real logic would call model.generate
        return GenerationResult(text=\"\", tokens=None, logprobs=None)

    def get_logits(self, prompt: str) -> Any:
        raise NotImplementedError(\"get_logits is not implemented in HFBitsAndBytesAdapter stub.\")

    def profile_inference(self, prompt: str, repetitions: int = 3) -> ProfileResult:
        # If model not loaded, return synthetic profile
        if self.model is None:
            return ProfileResult(cold_latency_ms=50.0, steady_latency_ms=30.0, peak_memory_mb=None, tokens_per_sec=None)
        raise NotImplementedError

# ------------------ Llama.cpp adapter (stub) ------------------
class LlamaCppAdapter(RuntimeAdapter):
    name = \"llama.cpp\"

    def __init__(self):
        self.model_spec = None
        self._available = None

    def _check_availability(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            import llama_cpp  # type: ignore
            self._available = True
        except Exception:
            self._available = False
        return self._available

    def load_model(self, model_spec: ModelSpec) -> None:
        if not self._check_availability():
            raise RuntimeError(\"llama_cpp python bindings not available. Install 'llama-cpp-python' to use this adapter.\")
        self.model_spec = model_spec
        # Defer actual load.

    def generate(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0, **kwargs) -> GenerationResult:
        if not self._check_availability():
            return GenerationResult(text=f\"[llama.cpp stub] {prompt}\", tokens=None, logprobs=None)
        # Real llama.cpp generation would go here.
        return GenerationResult(text=\"\", tokens=None, logprobs=None)

    def get_logits(self, prompt: str) -> Any:
        raise NotImplementedError(\"get_logits not implemented for llama.cpp stub.\")

    def profile_inference(self, prompt: str, repetitions: int = 3) -> ProfileResult:
        return ProfileResult(cold_latency_ms=80.0, steady_latency_ms=40.0, peak_memory_mb=None, tokens_per_sec=None)
