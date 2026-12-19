"""Isolated launcher for the pinned K-Search native world-model loop."""

from __future__ import annotations
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")


import argparse
from contextlib import contextmanager, ExitStack, redirect_stderr, redirect_stdout
import fcntl
from functools import partial
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import signal
import subprocess
import sys
import threading
import time
import traceback

from ks_provider import Provider, ProviderError, TraceWriteError, latest_smoke_record, settings_for_profile
from ks_tasks import ACTIVE_SECONDS, GPU_LOCK, PREPARED, TASK_SPECS, WSL_PROJECT, load_task
from ks_native import NativeTask, TARGET_GPU, sha256, write_json

ROOT = Path(__file__).resolve().parent
UPSTREAM_COMMIT = "53c8fab9a5e8fab2c86610d24fbec5067f90e115"
SEARCH_ROUND_CEILING = sys.maxsize  # The effective clock, not a candidate count, ends a timed run.
NATIVE_STAGNATION = 7
DEFAULT_PROVIDER = "deepseek"


class Halt(BaseException):
    """Control-plane interrupt that survives the native loop's API retries."""


class TracePersistenceError(BaseException):
    """Prevent the native planner's fallback handlers from swallowing trace write failures."""


class BudgetClock:
    def __init__(self, evaluator, state, save, limit=ACTIVE_SECONDS):
        self.evaluator = evaluator
        self.state = state
        self.save = save
        self.limit = limit
        self.started = time.monotonic()
        self.base_active = state["active_seconds"]
        self.base_queue = state["gpu_queue_seconds"]
        self.end = threading.Event()
        self.stop_requested = False
        self.in_api = False
        self.thread = threading.Thread(target=self.monitor, name="k-search-budget")

    def timings(self):
        queued = self.evaluator.queue_seconds()
        elapsed = max(0.0, time.monotonic() - self.started - queued)
        return self.base_active + elapsed, self.base_queue + queued

    def eligible(self):
        return not self.stop_requested and self.timings()[0] < self.limit

    def check(self):
        if self.stop_requested:
            raise Halt("stopped")
        if not self.eligible():
            raise Halt("budget_exhausted")

    def checkpoint(self):
        self.state["active_seconds"], self.state["gpu_queue_seconds"] = self.timings()
        self.save(self.state)

    def monitor(self):
        deadline = time.monotonic()
        while not self.end.wait(0.025):
            if not self.eligible():
                self.evaluator.cancel()
            if time.monotonic() >= deadline:
                self.checkpoint()
                deadline = time.monotonic() + 0.5

    def request_stop(self, *_):
        self.stop_requested = True
        if self.in_api:
            raise Halt("stopped")

    @contextmanager
    def api_scope(self):
        self.check()
        self.in_api = True
        try:
            active, _ = self.timings()
            signal.setitimer(signal.ITIMER_REAL, max(0.000001, self.limit - active))
            self.check()
            yield
        finally:
            self.in_api = False
            signal.setitimer(signal.ITIMER_REAL, 0)
        self.check()

    @staticmethod
    def api_alarm(*_):
        raise Halt("budget_exhausted")

    @contextmanager
    def running(self):
        old_stop = signal.signal(signal.SIGTERM, self.request_stop)
        old_int = signal.signal(signal.SIGINT, self.request_stop)
        old_alarm = signal.signal(signal.SIGALRM, self.api_alarm)
        self.thread.start()
        try:
            yield
        finally:
            self.end.set()
            self.thread.join()
            self.checkpoint()
            signal.signal(signal.SIGTERM, old_stop)
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGALRM, old_alarm)


def native_generator():
    from k_search.kernel_generators.kernel_generator_world_model import WorldModelKernelGeneratorWithBaseline

    class CheckpointedNativeGenerator(WorldModelKernelGeneratorWithBaseline):
        """Record the native planner's decisions and checkpoints alongside its API calls."""

        def configure_trace(self, task, trace_dir, segment):
            self.trace_task = task
            self.trace_dir = trace_dir
            self.trace_segment = segment
            self.trace_context_fields = {}
            self.trace_action = {}
            self.trace_decision = self.trace_checkpoint = self.cycle_attempt = 0
            self.cycle_start = 1
            self.previous_attempt = None

            for operation in ("ensure_initialized", "propose_action_nodes", "refine", "note_action_too_hard"):
                native_method = getattr(self._wm, operation)
                setattr(self._wm, operation, partial(self._trace_planning, operation, native_method))
            self._wm.choose_next_action_node_id = partial(
                self._trace_selection, self._wm.choose_next_action_node_id
            )

        def trace_context(self):
            return {"segment": self.trace_segment, **self.trace_action, **self.trace_context_fields}

        @contextmanager
        def _trace_phase(self, phase, **fields):
            previous = self.trace_context_fields
            self.trace_context_fields = {"phase": phase, **fields}
            try:
                yield
            finally:
                self.trace_context_fields = previous

        def _trace_planning(self, operation, native_method, **kwargs):
            with self._trace_phase(operation, native_round=kwargs.get("round_index")):
                if operation == "propose_action_nodes":
                    self.cycle_start = kwargs["round_index"]
                return native_method(**kwargs)

        def _trace_selection(self, native_method, *, definition_name):
            chosen = native_method(definition_name=definition_name)
            world_model = self._wm.get(definition_name)
            node = self._wm.get_node_obj(definition_name=definition_name, node_id=chosen) if chosen else {}
            parent = (node or {}).get("parent_id") or ("root" if chosen else None)
            ref = self._wm.get_solution_ref_for_node(definition_name=definition_name, node_id=parent) if parent else {}
            parent_solution = ref.get("solution_id")
            parent_record = self._solution_db.get(parent_solution) if self._solution_db is not None and parent_solution else None
            candidate_name = parent_record.solution_name if parent_record is not None else ""
            candidate_prefix = f"{definition_name}-candidate-"
            parent_candidate = None
            if candidate_name.startswith(candidate_prefix):
                parent_candidate = candidate_name.removeprefix(candidate_prefix)
            self.trace_decision += 1
            self.cycle_attempt = 0
            self.previous_attempt = None
            record = f"actions/{self.trace_segment:04d}-{self.trace_decision:08d}.json"
            self.trace_action = {
                "action_record": record, "action_node_id": chosen, "parent_node_id": parent,
                "parent_solution_id": parent_solution, "parent_candidate_id": parent_candidate,
            }
            self._write_trace(record, self.trace_context() | {
                "native_round": self.cycle_start, "action": (node or {}).get("action"),
                "status": "selected" if chosen else "frontier_exhausted",
                "world_model": json.loads(world_model) if world_model else None,
            })
            return chosen

        def _generate_code_from_prompt(self, prompt):
            if not hasattr(self, "trace_task"):
                return super()._generate_code_from_prompt(prompt)
            self.cycle_attempt += 1
            candidate = f"{self.trace_task.sequence + 1:08d}"
            with self._trace_phase(
                "code_generation", native_round=self.cycle_start + self.cycle_attempt - 1,
                cycle_attempt=self.cycle_attempt, candidate_id=candidate,
                previous_attempt_candidate_id=self.previous_attempt,
            ):
                result = super()._generate_code_from_prompt(prompt)
                call_id = self.client.latest_call_id
                self.trace_task.generation_lineage = self.trace_context() | {
                    "model_call": f"model_calls/{call_id}.json",
                }
            self.previous_attempt = candidate
            return result

        def _write_trace(self, relative, value):
            path = self.trace_dir / relative
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise FileExistsError(path)
                write_json(path, value)
            except (OSError, ValueError) as error:
                raise TracePersistenceError(f"Cannot save local trace record {relative}") from error

        def _persist_world_model_snapshot(self, *, task):
            path = self._default_world_model_path(task=task)
            model = self._wm.get(task.name)
            if path is None or not model:
                raise TracePersistenceError("Native world model has no checkpoint")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                db = path.with_name("solution_db.jsonl")
                if db.exists():
                    with db.open("r+b") as stream:
                        os.fsync(stream.fileno())
                snapshot = json.loads(model)
                if hasattr(self, "trace_dir"):
                    self.trace_checkpoint += 1
                    record = f"checkpoints/{self.trace_segment:04d}-{self.trace_checkpoint:08d}.json"
                    self._write_trace(record, self.trace_context() | {
                        "last_candidate_id": f"{task.sequence:08d}" if task.sequence else None,
                        "world_model": snapshot,
                    })
                write_json(path, snapshot)
            except (OSError, ValueError) as error:
                raise TracePersistenceError("Cannot save the native world-model checkpoint") from error

    return CheckpointedNativeGenerator


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def lock(path):
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def worker_slot():
    slots = ROOT / "runs" / ".slots"
    slots.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for number in range(3):
            try:
                stack.enter_context(lock(slots / f"{number}.lock"))
                break
            except BlockingIOError:
                continue
        else:
            raise RuntimeError("All three K-Search execution slots are occupied")
        yield


def proc_start(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def run_provider(state, requested):
    recorded = state["api"].get("provider", "openai")
    if requested is not None and requested != recorded:
        raise ValueError(f"This run uses the {recorded} provider")
    return recorded


def stop_run(root, provider=None):
    state = read_json(root / "state.json")
    run_provider(state, provider)
    pid = state.get("pid")
    if not isinstance(pid, int) or not state.get("proc_start"):
        raise ValueError("Run has no active PID")
    process = os.pidfd_open(pid)
    try:
        if proc_start(pid) != state["proc_start"]:
            raise ValueError("Run PID has already exited or been reused")
        signal.pidfd_send_signal(process, signal.SIGTERM)
    finally:
        os.close(process)
    print("Sent graceful stop. Check state.json for the completed checkpoint.")


def verify_upstream():
    actual = subprocess.check_output(["git", "-C", str(ROOT / "upstream"), "rev-parse", "HEAD"],
                                     text=True, stderr=subprocess.DEVNULL).strip()
    if actual != UPSTREAM_COMMIT:
        raise ValueError(f"Expected upstream commit {UPSTREAM_COMMIT}, found {actual}")
    subprocess.run(["git", "-C", str(ROOT / "upstream"), "apply", "--check", "--reverse",
                    str(ROOT / "native-feedback.patch")], check=True)
    changed = subprocess.check_output(["git", "-C", str(ROOT / "upstream"), "status", "--porcelain"],
                                      text=True).splitlines()
    if changed != [" M k_search/kernel_generators/world_model.py"]:
        raise ValueError("Unexpected files in the upstream working tree")


def dry_run(task, run_id, provider=DEFAULT_PROVIDER):
    profile = settings_for_profile(provider)
    root = ROOT / "runs" / task.task_id / run_id
    candidate = root / "candidates/00000001/source/candidate.py"
    record = root / "evaluations/00000001"
    fields = {"candidate": str(candidate), "source_dir": str(candidate.parent),
              "output": str(record / "evaluation.json"), "shapes": ",".join(task.shape_ids),
              "phase": "search", "seeds": ",".join(map(str, task.search_seeds))}
    evaluator_argv = [arg.format_map(fields) for arg in task.evaluator["command"]]
    evaluator_argv.extend(["--gpu-ready", str(record / "gpu-ready"), "--gpu-permit", str(record / "gpu-permit")])
    return {
        "mode": "dry_run", "task": task.task_id, "interpreter": sys.executable,
        "upstream_commit": UPSTREAM_COMMIT, "native_entry": "WorldModelKernelGeneratorWithBaseline.generate",
        "run_dir": str(root), "candidate": str(candidate),
        "trace_dir": str(root / "trace"),
        "windows_run_dir": str(PureWindowsPath("//archive.invalid/runtime", *root.parts[1:])),
        "launcher_argv": ["bash", str(ROOT / "run.sh"), "--task", task.task_id, "--run-id", run_id,
                          "--provider", provider, "--launch"],
        **profile.public(), "budget_mode": "time_only", "active_seconds": ACTIVE_SECONDS,
        "gpu_lock": GPU_LOCK, "task_config_sha256": sha256(
            task.workspace / PREPARED / f"configs/{task.task_id}-serial-r1.json"),
        "adapter_sha256": {name: sha256(ROOT / name) for name in (
            "launch.py", "run.sh", "ks_native.py", "ks_tasks.py", "ks_evaluator.py",
            "ks_provider.py", "native-feedback.patch", "requirements.lock",
        )},
        "from_scratch": True, "stagnation_window": NATIVE_STAGNATION, "worker_slots": 3,
        "feedback_workloads": task.feedback_workloads, "num_feedback_workloads": None,
        "shapes": task.contract["workloads"], "search_seeds": task.search_seeds,
        "final_seeds": task.final_seeds, "final_repetitions": task.final_repetitions,
        "trusted_evaluator_argv_example": evaluator_argv,
    }


def choose_candidate(root):
    eligible = []
    for path in sorted((root / "candidates").glob("*/result.json")):
        row = read_json(path)
        if not row["eligible"]:
            continue
        snapshot = path.parent / "source/candidate.py"
        if sha256(snapshot) != row["sha256"]:
            raise ValueError(f"Candidate snapshot failed integrity check: {path.parent.name}")
        eligible.append((row["native_eval"]["metrics"]["score"], path.parent.name, row["sha256"]))
    if not eligible:
        return None
    score, record_id, digest = max(eligible, key=lambda row: row[0])
    return {"record_id": record_id, "sha256": digest, "search_score": score}


def resume_tree(root, task):
    directory = root / "native" / task.task_id / "world_model"
    tree = directory / "world_model.json"
    db = directory / "solution_db.jsonl"
    if not tree.exists():
        if db.exists() or any((root / "candidates").glob("*/source.json")):
            raise ValueError("Missing native checkpoint for a partially evaluated run")
        return None
    snapshot = read_json(tree)
    known = set()
    if db.exists():
        for line in db.read_text(encoding="utf-8").splitlines():
            if line.strip():
                known.add(json.loads(line)["solution_id"])
    referenced = {
        node["solution_ref"]["solution_id"] for node in snapshot["decision_tree"]["nodes"]
        if isinstance(node.get("solution_ref"), dict) and node["solution_ref"].get("solution_id")
    }
    if not referenced <= known:
        raise ValueError("Native checkpoint references missing SolutionDB IDs")
    return str(tree)


def verify_live_smoke(settings):
    result = latest_smoke_record(ROOT / "smoke", profile=settings.profile)
    if result is None or result["status"] != "passed" or any(
            result.get(key) != value for key, value in settings.public().items()):
        raise ValueError("Matching standalone model smoke has not passed")


def live_clients(native, trace_dir, settings, root, clock, state):
    raise RuntimeError("Historical live transport omitted from the public archive")


def run_search(task, root, state, resume, settings):
    evaluator = task.make_evaluator()
    clock = BudgetClock(evaluator, state, lambda value: write_json(root / "state.json", value))
    terminal_reason = None
    with clock.running():
        native = NativeTask(task, root, evaluator, clock=clock)
        tree = resume_tree(root, task) if resume else None
        try:
            trace_dir = root / "trace"
            generator, provider = live_clients(native, trace_dir, settings, root, clock, state)
            try:
                generator.client.close()
                generator.client = provider
                clock.check()
                generator.generate(task=native, max_opt_rounds=SEARCH_ROUND_CEILING,
                                   wm_stagnation_window=NATIVE_STAGNATION,
                                   continue_from_world_model=tree)
            finally:
                provider.close()
            terminal_reason = "native_frontier_exhausted"
        except Halt as halt:
            terminal_reason = str(halt)
        except (TracePersistenceError, TraceWriteError) as error:
            raise RuntimeError(str(error)) from error.__cause__
        except ValueError as error:
            if "No solution was generated (best_solution and last_solution are None)" not in str(error):
                raise
            terminal_reason = "native_frontier_exhausted"
    if terminal_reason == "stopped":
        return "stopped", terminal_reason
    selection = choose_candidate(root)
    write_json(root / "selection.json", selection)
    return ("search_finished" if selection else "no_qualified_candidate"), terminal_reason


def finalize(task, root):
    selection = read_json(root / "selection.json")
    source = root / "candidates" / selection["record_id"] / "source"
    if sha256(source / "candidate.py") != selection["sha256"]:
        raise ValueError("Frozen final candidate snapshot has changed")
    result_root = root / "final"
    result_root.mkdir(exist_ok=True)
    evaluator = task.make_evaluator()
    stopped = False
    done = threading.Event()

    def request_stop(*_):
        nonlocal stopped
        stopped = True

    def cancel_on_stop():
        while not done.wait(0.025):
            if stopped:
                evaluator.cancel()
                return

    thread = threading.Thread(target=cancel_on_stop, name="k-search-final-stop")
    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    thread.start()
    try:
        repetitions = []
        for index in range(1, task.final_repetitions + 1):
            if stopped:
                return "final_interrupted", "stopped"
            record_dir = result_root / f"rep-{index}"
            record_dir.mkdir(exist_ok=True)
            completed = record_dir / "completed.json"
            if not completed.exists():
                attempt = f"attempt-{len(list(record_dir.glob('attempt-*'))) + 1}"
                result = task.evaluate(source, record_dir, attempt, phase="final", evaluator=evaluator)
                if stopped or "cancelled" in (result.get("error") or "").lower():
                    return "final_interrupted", "stopped"
                if result["status"] not in {"ok", "incorrect"}:
                    raise RuntimeError("Trusted final evaluation did not return a complete verdict")
                write_json(completed, {"attempt": attempt, "outcome": result["feedback"],
                                       "queue_seconds": result["queue_seconds"], "gpu_seconds": result["gpu_seconds"]})
            repetitions.append(read_json(completed))
        scores = [row["outcome"]["speedup"] for row in repetitions if row["outcome"]["all_pass"]]
        all_pass = len(scores) == task.final_repetitions
        write_json(result_root / "summary.json", {
            "candidate": selection, "repetitions": repetitions, "all_pass": all_pass,
            "speedup": math.exp(math.fsum(map(math.log, scores)) / len(scores)) if all_pass else None,
        })
        return "completed", "final_passed" if all_pass else "final_evaluation_failed"
    finally:
        done.set()
        thread.join()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def execute(task, root, mode, provider=None):
    with worker_slot(), lock(root / "session.lock"):
        path = root / "state.json"
        if mode == "launch":
            if path.exists():
                raise ValueError("Run already exists. Use --resume for an interrupted search.")
            provider = provider or DEFAULT_PROVIDER
            settings = Provider.settings_from_env(profile=provider)
            verify_live_smoke(settings)
            state = {"status": "new", "task": task.task_id, "active_seconds": 0.0,
                     "gpu_queue_seconds": 0.0, "segments": 0, "protocol": dry_run(task, root.name, provider),
                     "api": settings.public(), "scheduling": "up to 3 workers, one global GPU lock"}
        else:
            state = read_json(path)
            provider = run_provider(state, provider)
            if state.get("protocol") != json.loads(json.dumps(dry_run(task, root.name, provider))):
                raise ValueError("Run protocol differs from the current frozen configuration")
            if mode == "resume":
                if state["status"] not in {"running", "stopped", "search_error"}:
                    raise ValueError(f"Cannot resume search in state {state['status']}")
                settings = Provider.settings_from_env(profile=provider)
                verify_live_smoke(settings)
                if settings.public() != state["api"]:
                    raise ValueError("Provider identity differs from the original run")
            else:
                if state["status"] == "completed":
                    print("Final evaluation already completed. Preserving existing artifacts.")
                    return
                if state["status"] not in {"search_finished", "final_running", "final_interrupted", "final_error"}:
                    raise ValueError(f"Cannot finalize run in state {state['status']}")
        for name in ("KSEARCH_API_KEY", "DEEPSEEK_API_KEY"):
            os.environ.pop(name, None)
        state.update(pid=os.getpid(), proc_start=proc_start(os.getpid()),
                     status="final_running" if mode == "finalize" else "running")
        state["segments"] += 1
        write_json(path, state)
        status, reason = ("final_error" if mode == "finalize" else "search_error"), "execution_error"
        try:
            if mode == "finalize":
                status, reason = finalize(task, root)
            else:
                status, reason = run_search(task, root, state, mode == "resume", settings)
        finally:
            state.update(status=status, reason=reason, pid=None, proc_start=None)
            write_json(path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASK_SPECS)
    parser.add_argument("--run-id", default="r1")
    parser.add_argument("--provider", choices=("deepseek", "openai"),
                        help="Provider for a new run (default: deepseek) or check an existing run's provider")
    modes = parser.add_mutually_exclusive_group()
    for name in ("dry-run", "launch", "resume", "finalize", "stop"):
        modes.add_argument("--" + name, action="store_const", const=name, dest="mode")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", args.run_id):
        parser.error("invalid run ID")
    if ROOT != WSL_PROJECT:
        parser.error(f"Run the isolated WSL copy under {WSL_PROJECT}")
    mode = args.mode or "dry-run"
    root = ROOT / "runs" / args.task / args.run_id
    if root.resolve() != root:
        parser.error("Run directories must be inside the isolated project and cannot be symlinks")
    if mode == "stop":
        stop_run(root, args.provider)
        return
    verify_upstream()
    task = load_task(args.task)
    if mode == "dry-run":
        print(json.dumps(dry_run(task, args.run_id, args.provider or DEFAULT_PROVIDER), indent=2, ensure_ascii=False))
        return
    os.umask(0o077)
    if mode == "launch":
        verify_live_smoke(Provider.settings_from_env(profile=args.provider or DEFAULT_PROVIDER))
        root.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(root)
    os.environ["WANDB_MODE"] = "disabled"
    with (root / "runner.log").open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stderr(log), redirect_stdout(log):
            try:
                execute(task, root, mode, args.provider)
            except Exception:
                traceback.print_exc()
                raise


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, ProviderError) as error:
        sys.exit(str(error))
