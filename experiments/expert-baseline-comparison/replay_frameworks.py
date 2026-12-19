"""Replay archived Atrex/KDA handoffs and failure paths in temporary CPU workspaces."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from prepare import DSA, GDN, HERE, LAB, MOE, OLD, encode, read

HISTORY = Path(LAB / "experiments/open-kernel-agents")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PauseEpisode(BaseException):
    pass


def replay_atrex(root, task):
    from control import Clock, Measurements, bundle, git, identity, write
    from launch import owned_toolchain
    from native import NoQualifiedBaseline, run_native

    owned_toolchain()
    history = HISTORY / "atrex/runs" / task / "r1"
    original = history / "campaign" / f"kernel_opt_{task}_common"
    committed = git(original, "rev-parse", "HEAD").decode().strip()
    original_files = bundle(original, committed)
    root.mkdir()
    clock = Clock(root, 21600)
    measurements = Measurements(root, task, clock)
    for path in (history / "evaluations").glob("*/receipt.json"):
        target = measurements.root / path.parent.name
        target.mkdir()
        for file in ("submission.json", "receipt.json"):
            shutil.copyfile(path.parent / file, target / file)
    replayed = measurements.latest(original_files)
    observations = {"task": task, "historical_head": committed, "supervisor_log": str(history / "supervisor.log"),
                    "verified_v0_evaluation_id": replayed["evaluation_id"] if replayed else None}
    if task == DSA:
        archived = git(original, "show", f"{committed}:candidates/v0/kernel.py")
        assert identity({**original_files, "candidates/v0/kernel.py": archived})[0] != replayed["source_sha256"]
        assert identity(original_files)[0] == replayed["source_sha256"]
    if task == MOE:
        assert replayed is None
        failed = measurements.failed_v0_receipts()
        correct = max(r["correctness_passed"] for r in failed)
        assert correct < 17
        observations["failed_receipts"] = [r["evaluation_id"] for r in failed]
        observations["maximum_correct_workloads"] = correct

    sessions, episodes = [], []

    def fake_turn(command, cwd, timeout, env=None):
        cwd = Path(cwd)
        if cwd.name != f"kernel_opt_{task}_common":
            assert not git(cwd, "status", "--porcelain", "--untracked-files=all")
            assert git(cwd, "check-ignore", ".orchestrator_mode.json").strip()
            assert not git(cwd, "ls-files", ".orchestrator_mode.json")
            assert (cwd / ".orchestrator_mode.json").is_file()
            episodes.append(str(cwd))
            raise PauseEpisode()
        sessions.append("diagnostic_retry" if "Recover V0 from the existing implementation" in command[-1] else "native_setup")
        if sessions[-1] == "native_setup":
            for name, data in original_files.items():
                file = cwd / name
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(data)
            (cwd / "memory").mkdir(exist_ok=True)
            # Minimal native V0 ledger copied from the original measurement's shape data.
            memory = read(original / "memory/v0.json")
            write(cwd / "memory/v0.json", memory)
            (cwd / "baseline_report.md").write_text("Archived V0 replay\n", encoding="utf-8")
            if task == DSA:
                snapshot = cwd / "candidates/v0/kernel.py"
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot.write_bytes(archived)
                git(cwd, "add", "-f", "candidates/v0/kernel.py")
            git(cwd, "add", *original_files, "memory/v0.json", "baseline_report.md")
            git(cwd, "commit", "-m", "V0: baseline kernel")
        return "", "", 0, False

    def after_prepare(campaign):
        head = git(campaign.workspace, "rev-parse", "HEAD").decode().strip()
        assert measurements.latest(bundle(campaign.workspace, head)) == replayed
        assert git(campaign.workspace, "ls-tree", "--name-only", head, ".gitignore").strip()
        assert not git(campaign.workspace, "ls-tree", "--name-only", head, ".orchestrator_mode.json")
        assert ".orchestrator_mode.json" in (campaign.workspace / ".gitignore").read_text()
        # Edit tracked implementation and add a real dependency independently.
        for addition in ({**original_files, "kernel.py": original_files["kernel.py"] + b"\n# changed\n"},
                         {**original_files, "dependency.py": b"VALUE = 1\n"}):
            assert measurements.latest(addition) is None
        for _ in range(2):
            try:
                campaign.run()
            except PauseEpisode:
                pass
            else:
                raise AssertionError("Episode did not reach the fake runner")
            campaign.prepare()
        assert len(episodes) == 2 and episodes[0] == episodes[1], episodes
        git(campaign.workspace, "diff", "--exit-code")

    try:
        run_native(root, task, measurements, fake_turn, preflight=True, check_prepared=after_prepare)
    except NoQualifiedBaseline:
        assert task == MOE
        observations["stop_reason"] = "no_qualified_baseline"
        assert sessions == ["native_setup", "diagnostic_retry"], sessions
        assert (root / "v0-diagnostic-retry.json").is_file()
    observations.update(fake_sessions=sessions, episode_established_and_resumed=bool(episodes),
                        episode_path=episodes[0] if episodes else None)
    return observations


def replay_kda(root):
    sys.path.insert(0, str(OLD / "kda/workflow"))
    driver = load("fyp_kda_driver", OLD / "kda/workflow/driver.py")
    launcher = load("fyp_kda_launcher", OLD / "kda/launch.py")
    gdn = HISTORY / "kda/runs" / GDN / "r1/workspace"
    rows, declared = driver.trusted_results(gdn), driver.decisions(gdn)
    outstanding = driver.reconcile(declared, {}, rows)
    repeated = [row for row in declared.values() if row["parent_candidate_id"] == row["candidate_id"]]
    assert repeated, "Historical GDN had no same-source decision"
    first = next(iter(declared))
    wrong = {**declared, first: {**declared[first], "parent_candidate_id": declared[first]["candidate_id"]}}
    try:
        driver.reconcile(wrong, {}, rows)
    except RuntimeError as error:
        assert "distinct" in str(error)
    else:
        raise AssertionError("First-candidate self-parent was accepted")
    dsa = HISTORY / "kda/runs" / DSA / "r1"
    root.mkdir()
    (root / "workspace/docs").mkdir(parents=True)
    workspace = root / "workspace"
    (workspace / "candidate").mkdir()
    dsa_rows = driver.trusted_results(dsa / "workspace")
    closeout = workspace / "docs/budget-closeout.md"
    shutil.copyfile(dsa / "workspace/docs/blockers.md", closeout)
    assert driver.implementation_stop(workspace, dsa_rows) == "budget_closeout"
    closeout.rename(workspace / "docs/blockers.md")
    assert driver.implementation_stop(workspace, dsa_rows) == "unresolved_implementation_blocker"
    (workspace / "docs/blockers.md").rename(closeout)
    # Replay the supervisor with a CPU process that produces the driver's structured stop.
    source_row = max((row for row in dsa_rows.values() if row["eligible"]),
                     key=lambda row: (row["log_score"], -row["active_seconds"]))
    measurement = dsa / "measurements" / source_row["evaluation_id"]
    archived = root / "measurements" / measurement.name
    shutil.copytree(measurement, archived, ignore=shutil.ignore_patterns("evaluation*", "gpu-*"))
    fake = root / "fake-driver.py"
    release = read(HERE / "release.json")
    settings = {key: release[key] for key in ("model", "effort")}
    fake.write_text(
        "import json,sys\nfrom pathlib import Path\n"
        f"assert sys.argv[sys.argv.index('--model')+1] == {settings['model']!r}\n"
        f"assert sys.argv[sys.argv.index('--effort')+1] == {settings['effort']!r}\n"
        "Path(sys.argv[sys.argv.index('--runtime')+1], 'workflow.json').write_text("
        "json.dumps({'stop_reason':'budget_closeout'}))\n", encoding="utf-8")
    from unittest.mock import patch
    fake_evaluator = SimpleNamespace(queue_seconds=lambda: 0.0, cancel=lambda: None)
    state = {"status": "new", "active_seconds": 7171.269789227001, "queue_seconds": 390.62266731800014, "attempt": 0}
    with patch.object(launcher, "prepare_workspace", return_value=workspace):
        result = launcher.search(root, state, read(OLD / "kda/task_inputs" / f"{DSA}.json"),
                                 fake_evaluator, {"task": DSA, "active_seconds": 7200,
                                                  "release_sha256": "cpu-replay",
                                                  **settings,
                                                  "auth_home": str(root / "unused-auth")}, fake, False)
    assert result["status"] == "awaiting_validation" and result["stop_reason"] == "budget_closeout"
    assert read(root / "selection.json")["evaluation_id"] == measurement.name
    final_calls = []

    def fake_final(source, record, *, phase):
        assert phase == "final" and (source / "candidate.py").is_file()
        final_calls.append(str(record))
        return {"status": "ok", "all_pass": True, "queue_seconds": 0.0, "gpu_seconds": 0.0,
                "latencies_us": {}, "log_score": source_row["log_score"]}

    fake_evaluator.evaluate = fake_final
    final = launcher.validate(root, dict(result), {}, fake_evaluator, {"validation_repetitions": 3})
    assert final["status"] == "complete" and len(final_calls) == 3
    return {"dsa": {"status": result["status"], "stop_reason": result["stop_reason"],
                    "final_selection_evaluation_id": measurement.name, "historical_blocker": str(dsa / "workspace/docs/blockers.md"),
                    "implementation_blocker_distinguished": True, "cpu_final_repetitions": len(final_calls)},
            "gdn": {"reconciled": len(declared), "identical_source_remeasurements": repeated,
                    "pending_adjudication": outstanding, "invalid_first_self_parent_rejected": True}}


def replay_moe_feedback():
    from shape_harness.release_evaluator import evaluation_diagnostics

    artifact = HISTORY / "kda/runs" / MOE / "r1/measurements/f2675043c58448b4a76d547964bc7c0a/evaluation.json"
    raw = read(artifact)
    assert len(raw["shapes"]) == 17
    for row in raw["shapes"].values():
        case, = row["workloads"].values()
        assert case["status"] == "candidate_error" and [check["seed"] for check in case["checks"]] == [0]
    uuid, = raw["shapes"]["t1"]["workloads"]
    case = raw["shapes"]["t1"]["workloads"][uuid]
    error = read(HERE / "kda-moe-offline-replay.json")["original_kernels"]["first"]
    case["checks"][0].update(failure_stage="compilation", error_summary=error["summary"].splitlines()[-1])
    diagnostic = evaluation_diagnostics({"raw_result": raw}, ["t1"], [0, 1, 2], ["output"])
    projected = diagnostic["shapes"]["t1"]["workloads"][uuid]
    assert projected["checked_seeds"] == [0] and projected["unchecked_seeds"] == [1, 2]
    assert projected["checks"][0]["failure_stage"] == "compilation"
    assert "cannot cast int32" in projected["checks"][0]["error_summary"]
    return {"raw_evaluation": str(artifact), "historical_generic_errors": 17,
            "cpu_projection_using_offline_compile_evidence": projected}


def replay_batch_accounting(root):
    sys.path.insert(0, str(OLD))
    from launch_atrex_kda_batch import Job

    root.mkdir()
    config = root / "goal-replay.json"
    config.write_bytes(encode({"run_dir": str(root), "active_seconds": 21600}))
    state = root / "state.json"
    state.write_bytes(encode({"status": "awaiting_validation", "search_active_seconds": 21599.9,
                              "search_queue_seconds": 31, "stop_reason": "goal_complete"}))
    for relative, phase, held, wait in (("evaluations/e000001", "search", 2, 3),
                                        ("checks/k000001", "search", 5, 7),
                                        ("profiles/p000001", "search", 11, 13),
                                        ("evaluations/e000002", "final", 17, 19)):
        directory = root / relative
        directory.mkdir(parents=True)
        (directory / "invocation.json").write_bytes(encode({"phase": phase}))
        (directory / "normalized.json").write_bytes(encode({"gpu_seconds": held, "queue_seconds": wait}))
    progress = Job("goal", DSA, configuration=config).progress()
    assert not progress["ran_full_budget"]
    assert progress["search_gpu_lock_held_seconds"] == 18 and progress["search_queue_seconds"] == 31
    assert progress["final_gpu_lock_held_seconds"] == 17 and progress["final_queue_seconds"] == 19
    return {"below_21600_marked_full": progress["ran_full_budget"],
            "search_lock_includes_quick_check_and_profile": True, "independent_final_queue_separate": True}


def replay_model_routes(root):
    import driver
    import launch
    from codex_session import _codex_command
    from smoke_workflow_cpu import FakeAppServer
    from shape_harness.codex_backend import CodexBackend
    from shape_harness.test_codex_backend import _FAKE
    from unittest.mock import patch

    release = read(HERE / "release.json")
    settings = {key: release[key] for key in ("model", "effort")}
    root.mkdir()
    workspace = root / "workspace"
    workspace.mkdir()
    with patch.object(launch, "_release", release):
        for native in (["codex", "exec", "--json", "fixture"],
                       ["codex", "exec", "resume", "--json", "00000000-0000-4000-8000-000000000001", "fixture"]):
            argv = _codex_command(native, workspace, **launch.model_settings())
            assert argv[argv.index("--model") + 1] == settings["model"]
            assert f'model_reasoning_effort="{settings["effort"]}"' in argv

    class EchoModel(FakeAppServer):
        def call(self, method, params, timeout):
            result = super().call(method, params, timeout)
            if method in ("thread/start", "thread/resume", "turn/start"):
                assert params["model"] == settings["model"]
                requested = params["effort"] if method == "turn/start" else params["config"]["model_reasoning_effort"]
                assert requested == settings["effort"]
            if method in ("thread/start", "thread/resume"):
                result["model"] = params["model"]
            return result

    for saved_id in (None, "thread-1"):
        app = EchoModel(workspace, effort=settings["effort"])
        thread = driver.open_thread(app, workspace, saved_id, **settings)
        driver.run_turn(app, workspace, thread, "implementation", "CPU fixture", **settings)

    server = root / "fake-goal-server.py"
    server.write_text(_FAKE, encoding="utf-8")
    config = read(HERE / "goal-configs" / f"{DSA}.json")
    assert {key: config["agent"][key] for key in settings} == settings
    result = CodexBackend([sys.executable, "-u", str(server), "goal_complete"]).generate({
        **settings, "workspace": str(workspace), "trace_dir": str(root / "trace"),
        "prompt": "CPU fixture", "native_goal": "Exercise the requested model arguments.",
        "budget_mode": "time_only", "max_seconds": 3,
    })
    assert result["status"] == "completed", result
    thread_start = next(row["params"] for row in read(workspace / "received.json") if row["method"] == "thread/start")
    assert thread_start["model"] == settings["model"]
    assert thread_start["config"]["model_reasoning_effort"] == settings["effort"]
    return {**settings, "atrex_fresh_and_resume_argv": True, "kda_start_resume_and_turn_rpc": True,
            "goal_thread_settings_rpc": True}


def main():
    sys.path.insert(0, str(OLD / "atrex"))
    with TemporaryDirectory(prefix="fyp-replay-") as temporary:
        root = Path(temporary)
        results = {}
        for task in (DSA, GDN, MOE):
            results[task] = replay_atrex(root / task, task)
        work = {"atrex": results, "kda": replay_kda(root / "kda"),
                "live_models": 0, "gpu_launches": 0}
        work["kda"]["moe"] = replay_moe_feedback()
        work["batch_accounting_cpu"] = replay_batch_accounting(root / "batch")
        work["model_routes_cpu"] = replay_model_routes(root / "models")
        (HERE / "framework-replay.json").write_bytes(encode(work))
    print("Archived Atrex/KDA workflows replayed")


if __name__ == "__main__":
    main()
