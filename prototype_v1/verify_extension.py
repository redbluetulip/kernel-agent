"""Retained CPU-only multi-task, multi-round extension acceptance via real CLIs."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiment-tools"))
import argparse
from copy import deepcopy
import json
import subprocess

from gdn import cpu_config
from shape_harness.storage import atomic_json, read_json

HERE = Path(__file__).resolve().parent


def command(argv, record):
    proc = subprocess.run([sys.executable, "-B", "-X", "utf8", *map(str, argv)], capture_output=True, encoding="utf-8")
    atomic_json(record, {"argv": list(map(str, argv)), "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr})
    if proc.returncode:
        raise AssertionError(f"CLI failed: {argv}: {proc.stderr[-4000:]}")


def verify(root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    store = root / "learning-store"
    manifest = {"tasks": {name: {"group": name, "split": "development"} for name in
                          ("history", "next-v1", "dev-a", "dev-b", "next-v2", "fixed", "original")}}
    manifest["tasks"]["holdout"] = {"group": "unseen-family", "split": "holdout"}
    atomic_json(root / "manifest.json", manifest)

    def config(name, mode="dynamic", intra=True, version=None):
        cfg = cpu_config({"noncached_tokens": 12000, "active_seconds": 150, "wall_seconds": 300}, "extension")
        cfg["task"]["id"] = name
        cfg["evaluator"]["global_gpu_lock"] = str(root / "fixture-gpu.lock")
        cfg["planner"] = {"mode": "p1", "proposer_count": 2, "max_workers": 2, "max_rounds": 2,
                          "extension": {"allocation_mode": mode, "intra_task": intra,
                                        "split": manifest["tasks"][name]["split"], "task_family": manifest["tasks"][name]["group"]}}
        if mode in ("experience", "prompt"):
            cfg["planner"]["extension"]["learning_store"] = str(store)
        if version:
            cfg["planner"]["extension"]["learning_version"] = version
        path = root / (name + ".json")
        atomic_json(path, cfg)
        return path

    def task(name, mode="dynamic", intra=True, version=None):
        path = config(name, mode, intra, version)
        command([HERE / "standalone.py", "--config", path, "--run-dir", root / name], root / (name + ".process.json"))
        state = read_json(root / name / "execution.json")
        assert state["status"] == "verified" and len(state["rounds"]) == 2
        if intra:
            assert state["knowledge"]["version"] == 2
            knowledge = read_json(root / name / "planning/r000002/view/knowledge.json")
            assert knowledge["version"] == 1
        return state

    history = task("history")
    first = read_json(root / "history/planning/r000001/allocation.json")["output"]
    second = read_json(root / "history/planning/r000002/allocation.json")["output"]
    assert first != second and "search-uncertainty" in second["assignments"][0]["evidence_ids"]
    task("fixed", "fixed_diverse", False)
    task("original", "original", False)
    learning_config = config("dev-a", "original", False)

    def learn(kind, name, source, extra=()):
        args = [HERE / "cross_task.py", "--kind", kind, "--config", learning_config,
                "--run-dir", root / name, "--store", store, "--source", root / source,
                "--manifest", root / "manifest.json", *extra]
        command(args, root / (name + ".process.json"))
        result = read_json(root / name / "learning-result.json")
        assert result["version"], result
        # Completed resume must not create another invocation or alter accounting.
        before = read_json(root / name / "execution.json")
        command([*args, "--resume"], root / (name + ".resume.json"))
        assert before == read_json(root / name / "execution.json")
        return result

    exp = learn("experience", "learn-v1", "history")
    next_v1 = task("next-v1", "experience")
    context = read_json(root / "next-v1/planning/r000001/calls/allocator/context.json")
    assert context["experience_version"] == exp["version"] and context["experiences"]["entries"]
    assert "measured-fast" in next_v1["workers"][0]["instruction"]
    revised = learn("experience", "revise-v1", "next-v1")
    assert revised["version"] != exp["version"]
    assert read_json(root / "next-v1/extension/snapshot.json")["learning"]["version"] == exp["version"]
    dev_a, dev_b = config("dev-a"), config("dev-b")
    learned = learn("prompt", "learn-v2", "history", ["--dev-config", dev_a, "--dev-config", dev_b])
    v2 = task("next-v2", "prompt")
    context2 = read_json(root / "next-v2/planning/r000001/calls/allocator/context.json")
    assert "experiences" not in context2 and "experience_version" not in context2
    prompt = (root / "next-v2/planning/r000001/calls/allocator/prompt.txt").read_text(encoding="utf-8")
    assert "diagnose duplicate routes" in prompt and "measured-fast" in v2["workers"][0]["instruction"]
    task("holdout", "prompt", version=learned["version"])
    blocked = subprocess.run([sys.executable, "-B", str(HERE / "cross_task.py"), "--kind", "prompt", "--config", str(learning_config),
                              "--run-dir", str(root / "blocked-holdout"), "--store", str(store), "--source", str(root / "holdout"),
                              "--manifest", str(root / "manifest.json")], capture_output=True, encoding="utf-8")
    atomic_json(root / "holdout-rejection.json", {"returncode": blocked.returncode, "stderr": blocked.stderr})
    assert blocked.returncode == 2 and "development" in blocked.stderr
    summary = {"evidence_kind": "cpu_fixture", "status": "passed", "rounds_per_task": 2,
               "tasks": ["history", "fixed", "original", "next-v1", "dev-a pair", "dev-b pair", "next-v2", "holdout"],
               "experience_versions": [exp["version"], revised["version"]], "policy_version": learned["version"],
               "policy_acceptance": learned["acceptance"], "real_model_gpu": "not_run"}
    atomic_json(root / "verification.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(verify(parser.parse_args().output), ensure_ascii=False, indent=2))
