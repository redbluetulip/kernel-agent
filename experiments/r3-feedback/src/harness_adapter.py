"""Minimal reuse of KernelAgent transport and CUDA timer, without optimization loop."""
import ast
import importlib
import importlib.util
import os
import re
import sys
import types
from pathlib import Path


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_timer(harness_root):
    return load_module(Path(harness_root) / "triton_kernel_agent/opt_worker_component/benchmarking/timing.py",
                       "_r3_kernelagent_timing").time_with_cuda_events


def api_parameters(model, messages, seed):
    params = {"model": model["model"], "messages": messages, "n": 1, "stream": False,
              model["token_parameter"]: model["max_output_tokens"]}
    if model.get("temperature") is not None:
        params["temperature"] = model["temperature"]
    if model["seed_supported"]:
        params["seed"] = seed
    if model.get("reasoning_effort"):
        params["reasoning_effort"] = model["reasoning_effort"]
    return params


class RealProvider:
    def __init__(self, cfg):
        model = cfg["model"]
        if not model["model"] or not os.environ.get(model["api_key_env"]):
            raise ValueError("Set the model ID and API key environment variable before real generation")
        # Import only the required upstream submodule, not providers/__init__.py.
        name = "_r3_upstream_providers"
        package = types.ModuleType(name)
        package.__path__ = [str(Path(cfg["experiment"]["harness_root"]) / "utils/providers")]
        sys.modules[name] = package
        base = importlib.import_module(name + ".openai_base").OpenAICompatibleProvider
        class Provider(base):
            @property
            def name(self):
                return "r3_openai_compatible"
        self.provider = Provider(model["api_key_env"], model["base_url"])
        if self.provider.client is None:
            raise RuntimeError("OpenAI SDK client unavailable")
        self.client = self.provider.client.with_options(timeout=model["timeout_seconds"], max_retries=0)

    def generate(self, params):
        response = self.client.chat.completions.create(**params)
        return {"response": response.model_dump(mode="json"),
                "transport_request_id": getattr(response, "_request_id", None)}


class MockProvider:
    """Synthetic parent echo. Never executed as a kernel; not a formal candidate."""
    def __init__(self, parent):
        self.parent = parent

    def generate(self, params):
        return {"synthetic": True, "response": {"id": "mock-" + str(params.get("seed", 0)),
                "model": "MOCK_NOT_A_MODEL", "system_fingerprint": "synthetic",
                "choices": [{"finish_reason": "stop", "message": {"content":
                    "```python\n# SYNTHETIC MOCK FIXTURE: parent echo, not experimental output\n" + self.parent + "\n```"}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}}


def extract_code(raw):
    choices = raw["response"].get("choices", [])
    if len(choices) != 1:
        raise ValueError("Expected exactly one completion")
    if choices[0].get("finish_reason") != "stop":
        raise ValueError("Non-stop completion (truncated/refused/tool call)")
    content = choices[0]["message"].get("content") or ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, re.DOTALL)
    code = blocks[0] if len(blocks) == 1 else content if "```" not in content else ""
    if not code.strip():
        raise ValueError("Expected a single complete Python module")
    contract_check(code)
    return code.rstrip() + "\n"


def contract_check(code):
    """Conservative lint, NOT a secure Python sandbox or semantic verifier."""
    tree = ast.parse(code)
    if not any(isinstance(n, ast.FunctionDef) and n.name == "kernel_function" for n in tree.body):
        raise ValueError("Missing kernel_function")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(n.name.split('.')[0] not in {"torch", "triton", "math"} for n in node.names):
                raise ValueError("Only torch, triton, math imports allowed")
        if isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split('.')[0] not in {"torch", "triton", "math"}:
                raise ValueError("Unsupported import")
            if node.module == "torch":
                raise ValueError("Use import torch rather than from torch import")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"open", "exec", "eval", "compile", "__import__", "getattr", "setattr"}:
                raise ValueError("Forbidden dynamic execution / I/O")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                if node.func.attr not in {"empty", "empty_like", "zeros", "zeros_like"}:
                    raise ValueError("Torch numerical work or non-allocation call forbidden")
    return tree
