"""Worker-specific CPU scenarios using the existing fake app-server and evaluator."""

import json
from pathlib import Path
import sys
import time

import fake_codex


def exercise(scenario, prompt, rendezvous):
    if Path("context.json").is_file():
        fake_codex.exercise_planner()
        return
    inputs = json.loads(Path("inputs.json").read_text(encoding="utf-8"))
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    assert "WORKSPACE.md" in prompt
    if scenario == "worker-provenance":
        exercise_provenance(inputs, task)
    elif scenario == "worker-gpu-budget":
        fake_codex.write_source("fast")
        first = fake_codex.evaluate(success=False)
        assert first["evaluation_id"] and not first["qualified"]
        second = fake_codex.evaluate(success=False)
        assert second["status"] == "budget_exhausted" and second["evaluation_id"] is None
    else:
        exercise_parallel(inputs, Path(rendezvous))


def exercise_provenance(inputs, task):
    candidate = Path("candidate/candidate.py")
    initial = inputs["initial"]["candidate_id"]
    reference = inputs["references"][0]["candidate_id"]
    assert "starter marker" in candidate.read_text(encoding="utf-8")
    assert "reference marker" in fake_codex.archive("source", reference, "--file", "candidate.py")
    fake_codex.write_source("slow")
    first = fake_codex.evaluate()
    assert first["qualified"] and first["candidate_id"] != initial

    candidate.unlink()
    missing = fake_codex.evaluate(success=False)
    assert missing["candidate_id"] is None and missing["evaluation_id"] is None
    assert json.loads(fake_codex.archive("show", missing["submission_id"]))["submission"]["status"] == "error"

    candidate.write_text("def broken(:\n", encoding="utf-8")
    broken = fake_codex.evaluate(success=False)
    assert broken["measurement_state"] == "process_failed"
    assert "SyntaxError" in fake_codex.archive("evidence", broken["submission_id"], "--file", "diagnostics.json")

    candidate.write_text(fake_codex.archive("source", reference, "--file", "candidate.py"), encoding="utf-8")
    fake_codex.archive("base", reference)
    candidate.write_text(candidate.read_text(encoding="utf-8") + "\n# refined reference\n", encoding="utf-8")
    profile = fake_codex.evaluate("profile", "--shape", task["shape_ids"][0])
    assert profile["profile_status"] == "collected" and not profile["qualified"]
    csv = fake_codex.archive("evidence", profile["submission_id"], "--file", "profile.csv")
    assert "Metric Unit" in csv
    fake_codex.archive("evidence", profile["submission_id"], "--file", "../configuration.json", success=False)
    retest = fake_codex.evaluate()
    assert retest["qualified"] and retest["candidate_id"] == profile["candidate_id"]
    assert retest["evaluation_id"] != profile["evaluation_id"]
    Path("worker-notes.md").write_text("Fixture: retained reference refinement after a profiling check.\n",
                                     encoding="utf-8")


def exercise_parallel(inputs, rendezvous):
    # This is a trusted fixture synchronization path, not a permitted Worker read root.
    # It deliberately supplies a real sibling submission ID to test the negative Archive lookup.
    assignment = inputs["assignment"]
    task_id = assignment["task_id"]
    index = int(task_id[-3:])
    round_id = assignment["round_id"]
    assert json.loads(Path(inputs["knowledge"]).read_text(encoding="utf-8")) == {"fixture": "frozen"}
    before = json.loads(fake_codex.archive("list"))["attempts"]
    if round_id == "r000001":
        assert not before
    else:
        assert len(before) == 2
        for row in before:
            assert fake_codex.archive("evidence", row["submission_id"], "--file", "diagnostics.json")

    peer_id = f"{round_id}-t{3 - index:03d}"
    fake_codex.write_source(("slow" if index == 1 else "fast") + f"\n# {task_id}")
    exchange(rendezvous, task_id, peer_id, "ready", True)
    outcome = fake_codex.evaluate()
    assert outcome["qualified"]
    foreign_id = exchange(rendezvous, task_id, peer_id, "submitted", outcome["submission_id"])
    fake_codex.archive("show", foreign_id, success=False)
    fake_codex.archive("evidence", foreign_id, success=False)
    after = json.loads(fake_codex.archive("list"))["attempts"]
    assert {row["submission_id"] for row in after} == {
        outcome["submission_id"], *(row["submission_id"] for row in before)
    }


def exchange(directory, task_id, peer_id, stage, value):
    own = directory / f"{task_id}.{stage}.json"
    staged = own.with_suffix(".tmp")
    staged.write_text(json.dumps(value), encoding="utf-8")
    staged.replace(own)
    peer = directory / f"{peer_id}.{stage}.json"
    deadline = time.monotonic() + 12
    while not peer.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert peer.exists(), f"Parallel peer did not reach rendezvous: {peer.name}"
    return json.loads(peer.read_text(encoding="utf-8"))


def guarded_evaluation():
    # An unsynchronized evaluator would hit exclusive creation instead of silently overlapping.
    import fake_gpu

    marker = Path(sys.argv[2])
    sys.argv = [sys.argv[0], *sys.argv[3:]]
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    candidate = Path(sys.argv[sys.argv.index("--candidate") + 1])
    phase = sys.argv[sys.argv.index("--phase") + 1]
    if marker.name == "gpu-budget.lock" and phase == "search":
        time.sleep(10)
    with marker.open("x", encoding="utf-8"):
        pass
    try:
        time.sleep(0.25)
        fake_gpu.main()
        assert output.is_file() and candidate.is_file()
    finally:
        marker.unlink()


if __name__ == "__main__":
    if sys.argv[1] == "guarded-eval":
        guarded_evaluation()
    else:
        fake_codex.exercise = exercise
        fake_codex.main()
