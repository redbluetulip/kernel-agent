"""Exercise the normal CLI from a clean directory with CPU-only subprocess fixtures."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from standalone import Archive, HERE
from fixtures.oracle_path import oracle_cache_path
from shape_harness.storage import atomic_json, bundle_hash, read_json


def verify_oracle_cache(run, receipts):
    expected = run / ".oracle-cache"
    for receipt in receipts:
        command = read_json(run / receipt["artifacts"] / "invocation.json")["command"]
        output_file = Path(command[command.index("--output") + 1])
        assert oracle_cache_path(output_file) == expected, output_file
    return expected


def run(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    empty_cwd = output / "launch-cwd"
    empty_cwd.mkdir()

    def invoke(script, *args, expected=0):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", str(HERE / script), *(str(arg) for arg in args)],
            cwd=empty_cwd, capture_output=True, encoding="utf-8", check=False, timeout=140,
        )
        assert result.returncode == expected, (script, args, result.stdout, result.stderr)
        return result

    def execute(name, scenario, seconds, tokens, *args, expected=0, agent_status="completed",
                held_out_submission=None):
        config = output / (name + ".json")
        root = output / name
        invoke("gdn.py", "--output", config, "--fixture", scenario, "--active-seconds", seconds,
               "--wall-seconds", seconds + 25, "--noncached-tokens", tokens)
        if held_out_submission:
            settings = read_json(config)
            settings["agent"]["command"].append(held_out_submission)
            atomic_json(config, settings)
        completed = invoke("standalone.py", "--config", config, "--run-dir", root, *args, expected=expected)
        (root / "launcher.stdout").write_text(completed.stdout, encoding="utf-8")
        state, final = (read_json(root / path) for path in ("execution.json", "final.json"))
        if state["agent_result"]["status"] != agent_status:
            raise AssertionError((state, (root / "trace" / "app-server.stderr.log").read_text(encoding="utf-8")))
        assert state["agent_result"]["usage_complete"] and state["agent_result"]["budget_tokens"] == 130
        assert state["evidence_kind"] == "cpu_fixture" and state["ended_at"]
        return root, state, final

    first, state_a, final_a = execute("A", "scratch", 60, 5000)
    assert final_a["status"] == "verified"
    start = final_a["selected"]["candidate_id"]
    reference = final_a["agent_recommendation"]
    assert start != reference and start == "c-" + bundle_hash(first / "delivery")
    verification = final_a["independent_verification"]
    held_out = verification["submission_id"]
    assert verification["candidate_id"] == start and verification["all_pass"]
    assert verification["evaluation_id"] != final_a["selected"]["evaluation_id"]
    records = [read_json(path) for path in (first / "archive" / "submissions").glob("*.json")]
    assert len(records) == 9, len(records)
    selected = next(row for row in records if row["submission_id"] == final_a["selected"]["submission_id"])
    assert set(selected["scope"]["seeds"]).isdisjoint(verification["scope"]["seeds"])
    assert all(row["execution_id"] == state_a["execution_id"] for row in records)
    assert len({row["evaluation_id"] for row in records}) == len(records)
    assert {row["status"] for row in records} == {"ok", "error", "incorrect"}
    origin = Archive(first)
    assert origin.get(held_out) == verification
    for operation, args in (("list", ["", "25"]), ("shapes", [start, "", "25"])):
        assert held_out not in {item["submission_id"] for item in origin.query(operation, args)["attempts"]}
    for row in records:
        assert row["candidate_id"] == "c-" + bundle_hash(first / row["artifacts"] / "source")
        assert read_json(first / row["artifacts"] / "invocation.json")["seeds"] == row["scope"]["seeds"]
        for artifact in row["record_files"]:
            assert (first / row["artifacts"] / artifact).is_file()
    profile = next(row for row in records if row["operation"] == "profile")
    assert profile["profile_status"] == "collected" and not profile["qualified"]
    assert "usecond" in (first / profile["artifacts"] / "profile.csv").read_text(encoding="utf-8")
    assert {"evaluate", "check", "profile"} <= {row["operation"] for row in records}
    cache_a = verify_oracle_cache(first, records)
    events_a = [json.loads(line) for line in (first / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {"archive.list", "archive.show", "archive.shapes", "archive.source", "archive.diff", "archive.report"} <= {
        entry["operation"] for entry in events_a if entry.get("status") == "ok"
    }
    before = bundle_hash(first / "read-only" / "bundles" / reference)
    instruction = "Fixture: keep the interface unchanged.\n保留精确来源。"
    second, state_b, final_b = execute(
        "B", "history", 15, 2000, "--initial", f"{first}#{start}", "--reference", f"{first}#{reference}",
        "--instruction", instruction, held_out_submission=held_out,
    )
    assert final_b["status"] == "verified" and state_b["execution_id"] != state_a["execution_id"]
    assert state_b["task_instruction"] == instruction
    assert (second / "prompt.txt").read_text(encoding="utf-8").endswith(instruction)
    assert state_b["provided"]["initial"]["execution_id"] == state_a["execution_id"]
    assert state_b["provided"]["references"][0]["candidate_id"] == reference
    assert before == bundle_hash(second / "read-only" / "bundles" / reference)
    assert before == bundle_hash(first / "read-only" / "bundles" / reference)
    assert final_b["selected"]["evaluation_id"] != final_a["selected"]["evaluation_id"]
    assert not (second / "archive" / "submissions" / (held_out + ".json")).exists()
    records_b = [row for row in Archive(second).all() if row["execution_id"] == state_b["execution_id"]]
    cache_b = verify_oracle_cache(second, records_b)
    assert cache_a != cache_b
    reimport = Archive(output / "archive-reimport")
    reimport.import_candidate(second, start)
    assert all(row["phase"] == "search" for row in reimport.all())
    failed_search = next(row for row in records if row["status"] == "error")
    reimport.import_candidate(first, failed_search["candidate_id"])
    assert reimport.query("show", [failed_search["submission_id"]])["submission"]["status"] == "error"
    original = reimport.get(selected["submission_id"])
    assert original["import_chain"] == [str(first), str(second)]
    assert original["artifact_origin"]["run"] == str(first)
    assert (Path(original["artifact_origin"]["run"]) / original["artifacts"] / "normalized.json").is_file()
    assert original["historical_reports"][state_a["execution_id"]]["reports"]
    imported = read_json(second / "archive" / "submissions" / (selected["submission_id"] + ".json"))
    assert imported["historical_reports"] == original["historical_reports"]
    _, _, no_final = execute("no-candidate", "none", 15, 2000, expected=1)
    assert no_final["status"] == "no_qualified_candidate" and no_final["selected"] is None
    failed, _, failed_final = execute("held-out-failure", "final-fail", 15, 2000, expected=1)
    assert failed_final["status"] == "verification_failed" and not (failed / "delivery").exists()
    assert failed_final["selected"]["candidate_id"] == failed_final["independent_verification"]["candidate_id"]
    _, _, incomplete = execute("incomplete", "incomplete", 15, 2000, expected=1)
    assert incomplete["status"] == "no_qualified_candidate"
    token_dir, token_state, token_final = execute("token-limit", "token-limit", 15, 100,
                                                  expected=1, agent_status="budget_exhausted")
    token_receipt = read_json(next((token_dir / "archive" / "submissions").glob("*.json")))
    assert token_state["stop_reason"] == "token_limit" and token_state["agent_interrupt_unix_seconds"]
    assert token_state["agent_result"]["token_limit_overshoot"] == 30
    assert token_receipt["status"] == "budget_exhausted" and token_receipt["evaluation_id"] is None
    assert token_final["status"] == "no_qualified_candidate"
    assert not list(empty_cwd.iterdir()), "Launcher wrote to its caller's working directory"
    result = {"evidence_kind": "cpu_fixture", "result": "passed", "task": "gdn_fwd",
              "a": {"execution_id": state_a["execution_id"], "chosen": start, "agent_recommendation": reference},
              "b": {"execution_id": state_b["execution_id"], "initial": start, "reference": reference},
              "historical_holdout": {"origin_receipt_retained": True, "worker_show_denied": True},
              "gdn_oracle_cache_paths": {"A": str(cache_a), "B": str(cache_b)},
              "failure_statuses": [no_final["status"], failed_final["status"], incomplete["status"]],
              "token_cutoff": token_state["stop_reason"]}
    atomic_json(output / "summary.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
