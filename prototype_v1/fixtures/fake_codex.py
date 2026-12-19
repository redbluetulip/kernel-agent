"""CPU app-server fixture. Runs the workspace CLIs through real subprocesses."""

import json
from pathlib import Path
import subprocess
import sys


def emit(message):
    print(json.dumps(message), flush=True)


def call(script, *argv, success=True):
    command = [sys.executable, "-X", "utf8", script, *argv]
    item = {"type": "commandExecution", "command": subprocess.list2cmdline(command), "cwd": str(Path.cwd())}
    emit({"method": "item/started", "params": {"threadId": "fixture-thread", "turnId": "fixture-turn",
                                               "item": item}})
    proc = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", check=False)
    emit({"method": "item/completed", "params": {"threadId": "fixture-thread", "turnId": "fixture-turn",
                                                 "item": {**item, "exitCode": proc.returncode,
                                                          "aggregatedOutput": proc.stdout + proc.stderr}}})
    if (proc.returncode == 0) != success:
        raise RuntimeError(f"Unexpected client exit {proc.returncode}: {proc.stdout[:2000]} {proc.stderr[:2000]}")
    return proc.stdout


def evaluate(*args, success=True):
    return json.loads(call("evaluate.py", *args, success=success))


def archive(*args, success=True):
    return call("archive.py", *args, success=success)


def write_source(marker):
    candidate = Path("candidate")
    (candidate / "helpers").mkdir(exist_ok=True)
    (candidate / "helpers" / "fixture.py").write_text("VALUE = 42\n", encoding="utf-8")
    (candidate / "candidate.py").write_text(
        f"# {marker}\nfrom helpers.fixture import VALUE\n\ndef run(**named_inputs):\n    return VALUE\n",
        encoding="utf-8")


def exercise_planner():
    context = json.loads(Path("context.json").read_text(encoding="utf-8"))
    assert not Path("evaluate.py").exists()
    index = json.loads(Path(context["archive"]["index"]).read_text(encoding="utf-8"))
    base = context["initial_id"] or next((ident for ident in index if ident.startswith("c-")), None)
    item = {"instruction": "Fixture optimization direction", "base_id": base,
            "reference_ids": list(context["initial_reference_ids"])}
    if context["role"] == "proposer":
        assert "proposal_batches" not in context
        result = {"proposals": [item]}
    else:
        if context["role"] == "integrator":
            proposals = [p for batch in context["proposal_batches"] for p in batch["proposals"]]
            assert proposals
            item["proposal_ids"] = [proposals[0]["id"]]
        tasks = [item]
        if context["limits"]["max_workers"] > 1:
            tasks.append({"instruction": "New fixture optimization direction", "base_id": base})
        result = {"tasks": tasks}
    Path("result.json").write_text(json.dumps(result), encoding="utf-8")


def exercise(scenario, prompt, held_out_submission=None):
    if scenario == "extension":
        from fake_extension import exercise_extension
        exercise_extension(prompt)
        return
    if scenario == "planner" and Path("context.json").is_file():
        exercise_planner()
        return
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = json.loads(Path("inputs.json").read_text(encoding="utf-8"))
    assert task["id"] == "gdn_fwd"
    assert "WORKSPACE.md" in prompt
    shape = task["shape_ids"][0]
    workload = task["workload_ids"][shape][0]
    if scenario == "planner":
        assert "Caller instruction follows verbatim" in prompt
        assert isinstance(json.loads(Path(inputs["knowledge"]).read_text(encoding="utf-8")), dict)
        assert json.loads(archive("list"))["status"] == "ok"
        write_source("slow" if inputs["assignment"]["task_id"].endswith("t001") else "fast")
        assert evaluate()["qualified"]
        return
    if scenario == "history":
        start, reference = inputs["initial"]["candidate_id"], inputs["references"][0]["candidate_id"]
        assert inputs["initial"]["kind"] == inputs["references"][0]["kind"] == "archive"
        attempts = json.loads(archive("list"))["attempts"]
        initial_search = next(row for row in attempts if row["candidate_id"] == start and row["qualified"])
        submission = initial_search["submission_id"]
        assert json.loads(archive("show", submission))["submission"]["phase"] == "search"
        shapes = json.loads(archive("shapes", start))["attempts"]
        assert any(row["operation"] == "check" for row in shapes)
        assert all(set(row["scope"]["seeds"]) <= {0, 1} for row in shapes)
        if held_out_submission:
            assert held_out_submission not in {row["submission_id"] for row in attempts + shapes}
            denied = json.loads(archive("show", held_out_submission, success=False))
            assert denied == {"status": "error", "error": "Submission is outside the visible Archive"}
        assert "Fixture" in prompt and start != reference
        assert "VALUE = 42" in archive("source", start, "--file", "helpers/fixture.py")
        assert "VALUE = 42" in archive("source", reference, "--file", "helpers/fixture.py")
        assert "Files:" in archive("diff", start, reference)
        assert "# fast" in Path("candidate/candidate.py").read_text(encoding="utf-8")
        result = evaluate()
        assert result["candidate_id"] == start
        evaluate("recommend", start)
        return
    assert inputs["initial"]["kind"] == "empty" and not inputs["references"]
    missing = evaluate(success=False)
    assert missing["status"] == "incorrect" and not missing["qualified"]
    failure = missing["diagnostics"]["shapes"][shape]["workloads"][workload]["checks"][0]
    assert failure["outputs"][0]["output"] == "output" and failure["outputs"][0]["max_abs_error"] == 0.25
    if scenario == "none":
        write_source("fast")
        check = evaluate("check", "--shape", shape, "--workload", workload)
        assert not check["qualified"]
        return
    if scenario == "incomplete":
        write_source("fast\n# incomplete")
        assert evaluate(success=False)["status"] == "incomplete_coverage"
        return
    if scenario == "final-fail":
        write_source("fast\n# fail-final")
        evaluate()
        return
    candidate = Path("candidate/candidate.py")
    candidate.write_text("def broken(:\n", encoding="utf-8")
    broken = evaluate(success=False)
    assert broken["measurement_state"] == "process_failed" and "SyntaxError" in broken["diagnostics"]["execution_error"]
    write_source("runtime-error")
    failed = evaluate(success=False)
    assert failed["measurement_state"] == "process_failed"
    write_source("slow")
    slow = evaluate()
    write_source("fast")
    check = evaluate("check", "--shape", shape, "--workload", workload)
    assert check["scope"]["workload_ids"] == {shape: [workload]} and not check["qualified"]
    profile_shape = next(s for s in task["shape_ids"] if len(task["workload_ids"][s]) > 1)
    profile = evaluate("profile", "--shape", profile_shape)
    assert not profile["qualified"] and not profile["latencies_us"]
    assert profile["scope"]["workload_ids"][profile_shape] == task["workload_ids"][profile_shape]
    assert profile["profile_scope"] == {"shape_id": profile_shape,
                                        "workload_id": task["workload_ids"][profile_shape][0], "seed": 0}
    metrics = Path(profile["profile_csv"]).read_text(encoding="utf-8")
    assert '"Metric Unit"' in metrics or "Metric Unit" in metrics
    assert "usecond" in metrics
    best = evaluate()
    repeated = evaluate()
    assert best["candidate_id"] == repeated["candidate_id"] == profile["candidate_id"] == check["candidate_id"]
    assert best["evaluation_id"] != repeated["evaluation_id"]
    attempts = json.loads(archive("list"))["attempts"]
    assert {broken["submission_id"], slow["submission_id"], best["submission_id"]} <= {
        row["submission_id"] for row in attempts
    }
    page = json.loads(archive("list", "--limit", "2"))
    assert len(page["attempts"]) == 2 and page["next_after"]
    rest = json.loads(archive("list", "--after", page["next_after"]))
    assert page["attempts"] + rest["attempts"] == attempts
    assert json.loads(archive("show", broken["submission_id"]))["submission"]["status"] == "error"
    assert archive("source", broken["candidate_id"], "--file", "candidate.py") == "def broken(:\n"
    assert "VALUE = 42" in archive("source", best["candidate_id"], "--file", "helpers/fixture.py")
    assert "# slow" in archive("diff", slow["candidate_id"], best["candidate_id"])
    full = json.loads(archive("shapes", best["candidate_id"]))["attempts"]
    page = json.loads(archive("shapes", best["candidate_id"], "--limit", "1"))
    rest = json.loads(archive("shapes", best["candidate_id"], "--after", page["next_after"]))
    assert len(full) == 4 and page["attempts"] + rest["attempts"] == full
    archive("report", best["candidate_id"], "Fixture: repaired the submission and demonstrated an improved timing.")
    evaluate("recommend", slow["candidate_id"])


def main():
    scenario = sys.argv[1]
    held_out_submission = sys.argv[2] if len(sys.argv) > 2 else None
    usage = {"method": "thread/tokenUsage/updated", "params": {"threadId": "fixture-thread",
             "turnId": "fixture-turn", "tokenUsage": {"total": {
                 "inputTokens": 120, "cachedInputTokens": 20, "outputTokens": 30
             }}}}
    for line in sys.stdin:
        request = json.loads(line)
        method, params = request.get("method"), request.get("params", {})
        if method == "initialize":
            emit({"id": request["id"], "result": {"userAgent": "standalone-cpu-fixture",
                                                    "codexHome": str(Path.cwd() / ".fixture")}})
        elif method == "thread/start":
            assert params["config"]["features.multi_agent"] is False
            assert params["config"]["features.goals"] is False
            emit({"id": request["id"], "result": {
                "thread": {"id": "fixture-thread"}, "model": params["model"],
                "reasoningEffort": params["config"]["model_reasoning_effort"],
                "activePermissionProfile": {"id": params["permissions"]},
                "sandbox": {"networkAccess": False}, "approvalPolicy": params["approvalPolicy"],
            }})
        elif method == "turn/start":
            emit({"id": request["id"], "result": {"turn": {"id": "fixture-turn", "status": "inProgress"}}})
            if scenario == "token-limit":
                emit(usage)
                continue
            exercise(scenario, params["input"][0]["text"], held_out_submission)
            emit({"method": "item/completed", "params": {"threadId": "fixture-thread", "turnId": "fixture-turn",
                                                         "item": {"type": "agentMessage", "text": "Fixture done."}}})
            emit(usage)
            emit({"method": "turn/completed", "params": {"threadId": "fixture-thread",
                                                         "turn": {"id": "fixture-turn", "status": "completed"}}})
        elif method == "turn/interrupt" and scenario == "token-limit":
            emit({"id": request["id"], "result": {}})
            write_source("fast")
            rejected = evaluate(success=False)
            assert rejected["status"] == "budget_exhausted" and rejected["evaluation_id"] is None
            emit({"method": "turn/completed", "params": {"threadId": "fixture-thread",
                                                         "turn": {"id": "fixture-turn", "status": "interrupted"}}})


if __name__ == "__main__":
    main()
