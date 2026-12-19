"""CPU fixtures and mocked transports only. Never run selected benchmark tasks."""
import ast
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"atrex-bench/src"),str(ROOT/"kernelmem")]
from bridge.tasks import generate_task, estimate
from bridge.evaluator import candidate_for_atrex, task_constants, latency_stats, validate_interface
from bridge.deepseek import request_options


@pytest.fixture
def reference(tmp_path):
    op = tmp_path/"fixture_op"
    op.mkdir()
    (op/"reference.py").write_text('''import torch
class Model(torch.nn.Module):
    def __init__(self, scale=2):
        super().__init__()
        self.scale=scale
    def forward(self, x):
        return {"a": x*self.scale, "b": x+1}
''')
    (op/"input.py").write_text('''import torch
def _make_inputs(n):
    return {"x": torch.arange(n,dtype=torch.float32,device="cpu")}
''')
    (op/"shapes.json").write_text(json.dumps({"17":{"init_kwargs":{"scale":3},"input_kwargs":{"n":8}}}))
    (op/"metadata.json").write_text(json.dumps({"id":"fixture","dtype":"fp32"}))
    return op


def test_generator_preserves_original_shape_and_kwargs(reference,tmp_path):
    output=tmp_path/"generated.py"
    generate_task(reference,"17",output)
    constants=task_constants(output)
    assert constants["ATREX_SHAPE_ID"]=="17"
    assert constants["ATREX_INIT_KWARGS"]=={"scale":3}
    assert constants["ATREX_INPUT_KWARGS"]=={"n":8}
    spec=importlib.util.spec_from_file_location("generated_fixture",output)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.get_init_inputs()=={"scale":3}
    assert list(module.get_inputs()[0].shape)==[8]


@pytest.mark.parametrize("fault,passed",[("none",True),("secondary",False),("missing",False),("dtype",False)])
def test_official_correctness_checks_complete_output(reference,tmp_path,fault,passed):
    from atrex_bench.eval.correctness import check_correctness
    expression={"none":'{"a":x*self.scale,"b":x+1}',
                "secondary":'{"a":x*self.scale,"b":x+100}',
                "missing":'{"a":x*self.scale}',
                "dtype":'{"a":(x*self.scale).to(torch.float16),"b":x+1}'}[fault]
    candidate=tmp_path/(fault+".py")
    candidate.write_text('import torch\nclass ModelNew(torch.nn.Module):\n    def __init__(self,scale=2):\n        super().__init__()\n        self.scale=scale\n    def forward(self,x):\n        return '+expression+'\n')
    adapted=candidate_for_atrex(candidate,tmp_path/(fault+"_adapted"))
    if fault in ("missing","dtype"):
        with pytest.raises(ValueError,match="mismatch"):
            validate_interface(reference/"reference.py",adapted,"17","cpu")
        return
    assert validate_interface(reference/"reference.py",adapted,"17","cpu")["status"]=="passed"
    result=check_correctness(reference/"reference.py",adapted,shape_id="17",device="cpu",num_correctness_cases=2)
    assert (result.status=="passed")==passed, result


def test_rejects_missing_modelnew(tmp_path):
    path=tmp_path/"bad.py"
    path.write_text("class Model: pass\n")
    with pytest.raises(ValueError,match="ModelNew"):
        candidate_for_atrex(path,tmp_path/"adapted")


def test_deepseek_request_is_independent_and_explicit():
    cfg=json.loads((ROOT/"config.json").read_text())
    request=request_options("code", "rules", "deepseek-flash", 32768, cfg)
    assert request["messages"]==[{"role":"system","content":"rules"},{"role":"user","content":"code"}]
    assert request["extra_body"]=={"thinking":{"type":"enabled"}}
    assert request["reasoning_effort"]=="high"
    assert "temperature" not in request


def test_nonpositive_latency_never_scores():
    with pytest.raises(RuntimeError,match="valid positive"):
        latency_stats(SimpleNamespace(error=None,samples=[SimpleNamespace(end_to_end_time_ms=0)]))


def test_adapter_uses_local_reference_and_preserves_failure(monkeypatch,reference,tmp_path):
    import bridge.evaluator as evaluator
    import atrex_bench.eval.correctness as correctness
    import atrex_bench.eval.performance as performance
    from atrex_bench.eval.correctness import CorrectnessShapeResult
    from atrex_bench.eval.performance import PerformanceShapeResult,PerformanceSample
    import shutil
    fixture_root=tmp_path/"runtime"
    shutil.copytree(reference,fixture_root/"atrex-bench/data/fixture_op")
    (fixture_root/"config.json").write_text(json.dumps({"atol":0.01,"rtol":0.05,"correctness_cases":3,"benchmark_mode":"eager"}))
    monkeypatch.setattr(evaluator,"ROOT",fixture_root)
    monkeypatch.setattr(evaluator,"validate_interface",lambda *a,**kw:{"status":"passed","outputs":[]})
    task=tmp_path/"task.py"
    generate_task(reference,"17",task)
    candidate=tmp_path/"code/candidate.py"
    candidate.parent.mkdir()
    candidate.write_text("class ModelNew: pass\n")
    calls=[]
    monkeypatch.setattr(correctness,"check_correctness",lambda *a,**kw:CorrectnessShapeResult(status="passed"))
    def timer(candidate_path,reference_path,**kwargs):
        calls.append((candidate_path,reference_path,kwargs))
        return PerformanceShapeResult(samples=[PerformanceSample(end_to_end_time_ms=2.0 if candidate_path==reference_path else 1.0)])
    monkeypatch.setattr(performance,"benchmark_performance",timer)
    result=evaluator.compare_and_bench(task,candidate)
    assert result["ref_latency_ms"]["avg"]==2.0
    assert result["test_latency_ms"]["avg"]==1.0
    assert calls[0][0]==calls[0][1]
    assert all(c[2]["shape_id"]=="17" for c in calls)
    monkeypatch.setattr(correctness,"check_correctness",lambda *a,**kw:CorrectnessShapeResult(status="failed",reason="wrong secondary output"))
    with pytest.raises(RuntimeError,match="correctness failed"):
        evaluator.compare_and_bench(task,candidate)
    assert len(calls)==2


def test_selected_shapes_are_original_and_within_caps():
    manifest=json.loads((ROOT/"task_manifest.json").read_text())
    cfg=json.loads((ROOT/"config.json").read_text())
    for row in manifest["tasks"]:
        original=json.loads((ROOT/"atrex-bench/data"/row["operator"]/"shapes.json").read_text())[row["shape_id"]]
        assert original["input_kwargs"]==row["input_kwargs"]
        assert original["init_kwargs"]==row["init_kwargs"]
        assert row["input_bytes"]<=cfg["max_input_mib"]*1024**2
        assert row["estimated_peak_bytes"]<=cfg["max_estimated_peak_mib"]*1024**2


def test_prompt_pipeline_without_model_or_profiler():
    import pandas as pd
    from prompts.judger_optimization_memory_latest import build_judger_optimization_prompts
    from prompts.optimization_memory_latest import build_optimization_prompt
    from prompts.judger_repair_memory import build_correctness_prompts
    from prompts.error_memory import build_error_prompt
    manifest=json.loads((ROOT/"task_manifest.json").read_text())
    task=ROOT/"tasks"/(manifest["suites"]["smoke"][0]+".py")
    gpu=json.loads((ROOT/"config.json").read_text())["gpu_name"]
    sys_prompt,user_prompt=build_judger_optimization_prompts(arch_path=task,gpu_name=gpu,ncu_metrics_block="synthetic fixture metrics",cuda_code="fixture",metrics_df=None,optimization_history=[{"round":1,"optimization_strategy":{"method_name":"fixture","modification plan":"test"},"speedup":1.1,"test_passed":True}])
    assert "Previous Attempt #1" in user_prompt
    assert "synthetic fixture metrics" in user_prompt
    opt=build_optimization_prompt(task,gpu_name=gpu,history_block="HISTORY_SENTINEL",optimization_suggestion={"method_name":"fixture","modification plan":"preserve dtype"})
    assert "preserve dtype" in opt
    assert "HISTORY_SENTINEL" not in opt  # Preserve upstream memory semantics.
    _,diagnosis=build_correctness_prompts(error_log="fixture error",arch_path=task,cuda_code="fixture",repair_history=[{"error_log":"old fixture error","problem_identification":{"minimal_fix":"fix bounds"},"runnable":False}])
    assert "fix bounds" in diagnosis
    repair=build_error_prompt(old_code="fixture",error_log="fixture error",problem={"minimal_fix":"fix bounds"},gpu_name=gpu)
    assert "fix bounds" in repair
