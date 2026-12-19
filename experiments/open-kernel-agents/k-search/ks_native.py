"""Adapt the frozen task to K-Search's native Solution and EvalResult interfaces."""

import hashlib
import json
import os
from pathlib import Path

from k_search.tasks.task_base import BuildSpec, EvalResult, Solution, SourceFile, SupportedLanguages

TARGET_GPU = "NVIDIA RTX 4060 Laptop 8 GiB (SM89)"
CODE_FORMAT = (
    "Return complete candidate.py in one Python code block. Export run(**named_inputs) "
    "as specified below. Use Triton or a self-contained custom CUDA implementation for "
    "main computation. Do not read reference/baseline code, access external solutions, "
    "invoke a profiler/evaluator directly, or access the GPU outside the trusted evaluation. "
    "Available runtime is Python 3.10, Torch 2.9.1+cu126, Triton 3.5.1, CUDA 12.6. "
    "Keep all implementation in this one file, including any embedded CUDA source."
)
SCORE_NAME = "frozen_shape_weighted_geomean_speedup"


def write_json(path, value):
    scratch = path.with_suffix(path.suffix + ".tmp")
    with scratch.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    scratch.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert_feedback(result):
    feedback = result["feedback"]
    metrics = {"feedback_scope": feedback["scope"]}
    summary = []
    for shape, row in feedback["shapes"].items():
        rows = row["workloads"]
        passed = sum(item["status"] == "pass" for item in rows.values())
        if row["all_pass"]:
            summary.append(f"{shape}: {passed}/{len(rows)} pass, {row['candidate_us']:.4f} us, {row['speedup']:.4f}x")
        else:
            statuses = ", ".join(f"{uuid}={item['status']}" for uuid, item in rows.items()
                                 if item["status"] not in ("pass", "unreported"))
            summary.append(f"{shape}: {passed}/{len(rows)} pass" + (f" ({statuses})" if statuses else ""))
    if feedback["all_pass"]:
        metrics.update(score=feedback["speedup"], score_name=SCORE_NAME,
                       min_shape_speedup=feedback["min_shape_speedup"])
    metrics["shape_feedback"] = "\n".join(summary)
    # The raw trusted process log can include oracle paths and is restricted to evidence.
    excerpt = f"Trusted evaluation status: {result['status']}\n" + metrics["shape_feedback"]
    return EvalResult(status="passed" if feedback["all_pass"] else "failed",
                      mean_vs_baseline_factor=metrics.get("score"), metrics=metrics, log_excerpt=excerpt)


class NativeTask:
    def __init__(self, frozen, root, evaluator, *, clock=None, smoke_source=None):
        self.frozen = frozen
        self.name = frozen.task_id
        self.root = Path(root)
        self.evaluator = evaluator
        self.clock = clock
        self.smoke_source = smoke_source
        self.feedback_workloads = frozen.feedback_workloads
        self.last_result = self.last_eval = None
        self.generation_lineage = None
        self.records = self.root / "evaluations"
        self.sources = self.root / "candidates"
        for path in (self.records, self.sources):
            path.mkdir(exist_ok=True)
        self.sequence = max((int(p.name) for p in self.sources.iterdir()
                             if p.is_dir() and p.name.isdecimal()), default=0)

    def get_definition_text(self, language=None):
        contract = dict(self.frozen.contract)
        # This instruction applies to the old host agent, while K-Search evaluates automatically.
        contract["description"] = contract["description"].replace(
            "Save and evaluate promising complete versions during each turn and keep improving after reaching a performance milestone.",
            "Each complete candidate is evaluated by the native search loop; continue improving after reaching a performance milestone.",
        )
        contract["workload_axes"] = self.frozen.feedback_axes
        spec = json.dumps(contract, ensure_ascii=False, separators=(",", ":"))
        if "Reference Implementation:" in spec:
            raise ValueError("Task spec exposes a native reference-code marker")
        return (f"Name: {self.name}\nObjective: all UUIDs correct and maximize frozen "
                "equal-weight Shape geometric-mean speedup.\n"
                + CODE_FORMAT + "\nFrozen full-workload task specification:\n" + spec)

    def get_code_format_text(self, *, language, target_gpu):
        return CODE_FORMAT

    def code_for_world_model_from_raw(self, *, raw, language):
        return str(raw or "")

    def make_solution_from_generated_code(self, *, cleaned_code, raw_code, round_num, model_name,
                                          target_gpu, language):
        if language != "triton" or not isinstance(cleaned_code, str) or not cleaned_code.strip():
            raise ValueError("Expected one complete Python candidate body from K-Search")
        return Solution(
            name=f"{self.name}-candidate-{self.sequence + 1:08d}", definition=self.name,
            author=model_name, spec=BuildSpec(SupportedLanguages.TRITON, [target_gpu], "candidate.py::run"),
            sources=[SourceFile("candidate.py", cleaned_code)],
        )

    def get_solution(self, solution_name):
        return None

    def seed_eval_for_base_solution(self, **kwargs):
        raise ValueError("This frozen task starts from scratch")

    def get_config_for_logging(self):
        return {"task": self.name, "feedback_workloads": list(self.feedback_workloads),
                "num_feedback_workloads": None, "from_scratch": True}

    def get_last_round_trace_logs_for_prompt(self):
        return self.last_eval.log_excerpt if self.last_eval else ""

    def run_benchmark(self, *, solution, config=None, dump_traces=False, round_num=None):
        if self.clock is not None:
            self.clock.check()
        entry = solution.get_entry_source()
        if (solution.definition != self.name or entry is None or len(solution.sources) != 1
                or entry.path != "candidate.py" or solution.spec.entry_point != "candidate.py::run"):
            raise ValueError("Unexpected native solution entry point")
        self.sequence += 1
        record_id = f"{self.sequence:08d}"
        candidate = self.sources / record_id
        candidate.mkdir(exist_ok=False)
        if self.smoke_source is None:
            source = candidate / "source"
            source.mkdir()
            snapshot = source / "candidate.py"
            with snapshot.open("xb") as stream:
                stream.write(entry.content.encode())
                stream.flush()
                os.fsync(stream.fileno())
            snapshot.chmod(0o444)
        else:
            source = self.smoke_source
            snapshot = source / "candidate.py"
            if snapshot.read_bytes() != entry.content.encode():
                raise ValueError("Fixed-code smoke source changed in native handoff")
        digest = sha256(snapshot)
        source_record = {"sha256": digest, "native_round": round_num, "name": solution.name,
                         "solution_id": solution.hash(), "smoke": self.smoke_source is not None}
        if self.generation_lineage is not None:
            if self.generation_lineage["candidate_id"] != record_id or self.generation_lineage["native_round"] != round_num:
                raise ValueError("Native candidate does not match its recorded generation")
            source_record["lineage"] = self.generation_lineage
            self.generation_lineage = None
        write_json(candidate / "source.json", source_record)
        result = self.frozen.evaluate(source, self.records, record_id, evaluator=self.evaluator,
                                      smoke=self.smoke_source is not None)
        eval_result = convert_feedback(result)
        within_budget = self.clock is None or self.clock.eligible()
        write_json(candidate / "result.json", {"native_eval": eval_result.to_dict(include_log_excerpt=True),
                                               "sha256": digest, "within_budget": within_budget,
                                               "eligible": within_budget and result["feedback"]["eligible_for_selection"]})
        self.last_result, self.last_eval = result, eval_result
        if self.clock is not None:
            self.clock.check()
        return eval_result


def gpu_smoke_handoff(frozen, source, root, evaluator):
    task = NativeTask(frozen, root, evaluator, smoke_source=source)
    fixed = (source / "candidate.py").read_bytes().decode("utf-8")
    solution = task.make_solution_from_generated_code(cleaned_code=fixed, raw_code=fixed, round_num=1,
                                                      model_name="fixed-smoke", target_gpu=TARGET_GPU, language="triton")
    task.run_benchmark(solution=solution, round_num=1)
    return task.last_result
