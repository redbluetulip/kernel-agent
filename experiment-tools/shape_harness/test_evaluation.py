"""CPU subprocess tests; no GPU, model, credentials or existing experiment use."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from shape_harness.evaluation import CommandEvaluator, _GlobalLock, _ProcessTree, normalize_result


FAKE = r'''
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--candidate'); p.add_argument('--output'); p.add_argument('--shapes')
p.add_argument('--phase'); p.add_argument('--seeds'); p.add_argument('--behavior',default='ok')
p.add_argument('--events'); p.add_argument('--marker'); p.add_argument('--sleep',type=float,default=0)
p.add_argument('--mode', default='evaluate')
p.add_argument('--ncu'); p.add_argument('--ncu-launch-cap'); p.add_argument('--ncu-report')
p.add_argument('--gpu-ready',type=Path); p.add_argument('--gpu-permit',type=Path)
p.add_argument('--prepare-sleep',type=float,default=0); p.add_argument('--workload')
a=p.parse_args()
def event(kind):
    if a.events:
        with open(a.events,'a') as f: f.write(json.dumps({'kind':kind,'pid':os.getpid(),'at':time.monotonic()})+'\n')
if a.gpu_ready:
    event('prepare')
    time.sleep(a.prepare_sleep)
    if a.behavior=='prepare_error': sys.exit(4)
    a.gpu_ready.touch(exist_ok=False)
    while not a.gpu_permit.is_file(): time.sleep(0.01)
event('start')
if a.behavior in ('child','orphan'):
    child='import time; from pathlib import Path; time.sleep(1.3); Path('+repr(a.marker)+').write_text("survived")'
    subprocess.Popen([sys.executable,'-c',child])
if a.behavior=='child': time.sleep(30)
time.sleep(a.sleep)
shapes=a.shapes.split(',')
if a.behavior=='missing': shapes=shapes[:-1]
rows={s:{'all_pass':True,'candidate':{'median_us':10.0+i}} for i,s in enumerate(shapes)}
if a.behavior=='nan': rows[shapes[0]]['candidate']['median_us']=float('nan')
if a.behavior=='zero': rows[shapes[0]]['candidate']['median_us']=0
if a.behavior=='partial_fail': rows[shapes[0]]['all_pass']=False
incorrect = a.behavior in ('incorrect', 'incorrect_nan', 'exit_incorrect', 'exit_conflicting')
if incorrect and a.behavior!='exit_conflicting':
    for row in rows.values(): row['all_pass']=False
if a.behavior=='incorrect_nan':
    rows[shapes[0]]['checks']=[{'all_pass':False, 'outputs':[
        {'pass':False, 'max_abs_error':float('nan'), 'atol':0.0002, 'rtol':0.002}]}]
if a.mode=='check' and a.workload:
    for row in rows.values():
        row['workloads']={a.workload:{'all_pass':row['all_pass']}}
result={'mode':'profile' if a.behavior=='profile' else a.mode,'all_pass':not incorrect,
        'shapes':rows,'observed_seeds':a.seeds,'observed_phase':a.phase,'candidate_path':a.candidate}
Path(a.output).write_text(json.dumps(result))
if a.ncu_report and a.mode=='profile' and result['all_pass']:
    Path(a.ncu_report).write_text(a.behavior)
event('end')
if a.behavior=='nonzero':
    print('x' * 4500, file=sys.stderr)
    print('CPU simulated compiler error', file=sys.stderr)
    sys.exit(7)
'''


FAKE_NCU = r'''
import json
from pathlib import Path
import subprocess
import sys

args = sys.argv[1:]
if args[0] == '--import':
    report = Path(args[1]).read_text()
    if report == 'bad_import':
        print('CPU simulated NCU import error', file=sys.stderr)
        sys.exit(9)
    print('"Kernel Name","Metric Name","Metric Value"')
    if report != 'empty_csv':
        print('"fake_kernel","Duration","1.00"')
    sys.exit(0)

export_index = args.index('--export') + 1
evaluator_args = args[export_index + 1:]
result = subprocess.run(evaluator_args)
output = Path(evaluator_args[evaluator_args.index('--output') + 1])
behavior = evaluator_args[evaluator_args.index('--behavior') + 1]
if result.returncode == 0 and json.loads(output.read_text())['all_pass'] and behavior != 'missing_report':
    Path(args[export_index]).with_suffix('.ncu-rep').write_text(behavior)
if behavior in ('exit_incorrect', 'exit_correct', 'exit_conflicting'):
    print('CPU simulated nonzero NCU exit', file=sys.stderr)
    sys.exit(8)
sys.exit(result.returncode)
'''


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="shape-eval-test-")
        self.root = Path(self.temp.name)
        self.source = self.root / "source with spaces"
        self.source.mkdir()
        (self.source / "candidate.py").write_text("# CPU test fixture; never executed\n")
        self.fake = self.root / "fake evaluator.py"
        self.fake.write_text(FAKE)

    def tearDown(self):
        self.temp.cleanup()

    def config(self, behavior="ok", **extra):
        config = {"command": [sys.executable, str(self.fake), "--candidate", "{candidate}",
                              "--output", "{output}", "--shapes", "{shapes}", "--phase", "{phase}",
                              "--seeds", "{seeds}", "--behavior", behavior],
                  "global_gpu_lock": str(self.root / "shared.lock"), "timeout_seconds": 10,
                  "search_seeds": [0, 1], "final_seeds": [101, 102]}
        config.update(extra)
        return config

    def evaluate(self, behavior="ok", **extra):
        return CommandEvaluator(self.config(behavior, **extra), ["small", "large"]).evaluate(
            self.source, self.root / (behavior + "-record"))

    def profile_config(self, behavior="ok"):
        config = self.config(behavior, profile={"ncu": str(self.root / "fake-ncu"), "launch_cap": 8})
        config["command"] += ["--mode", "evaluate"]
        return config

    def profile(self, behavior="ok", shape="large"):
        fake_ncu = self.root / "fake ncu.py"
        fake_ncu.write_text(FAKE_NCU)
        config = self.profile_config(behavior)
        evaluator = CommandEvaluator(config, ["small", "large"])

        def run_fake_ncu(command, cwd, log, **kwargs):
            self.assertEqual(command[0], config["profile"]["ncu"])
            other = _GlobalLock(self.root / "shared.lock")
            other.open()
            try:
                self.assertFalse(other.try_acquire(), "GPU lock must cover both profiling and CSV import")
            finally:
                other.close()
            return _ProcessTree([sys.executable, str(fake_ncu), *command[1:]], cwd, log, **kwargs)

        with patch("shape_harness.evaluation._ProcessTree", side_effect=run_fake_ncu):
            return evaluator.profile(self.source, self.root / (behavior + "-profile"), shape)

    def test_full_success_and_explicit_final_seed_substitution(self):
        evaluator = CommandEvaluator(self.config(), ["small", "large"])
        result = evaluator.evaluate(self.source, self.root / "result", phase="final")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["latencies_us"], {"small": 10.0, "large": 11.0})
        self.assertEqual(result["raw_result"]["observed_seeds"], "101,102")
        self.assertEqual(result["raw_result"]["observed_phase"], "final")
        self.assertEqual(result["raw_result"]["candidate_path"], str(self.source / "candidate.py"))
        self.assertGreater(result["gpu_seconds"], 0)
        self.assertEqual(json.loads((self.root / "result/normalized.json").read_text()), result)

    def test_invalid_results_never_produce_latencies(self):
        for behavior, status in (("missing", "error"), ("nan", "error"), ("zero", "error"),
                                 ("profile", "error"), ("incorrect", "incorrect"),
                                 ("partial_fail", "incorrect"), ("nonzero", "error")):
            with self.subTest(behavior=behavior):
                result = self.evaluate(behavior)
                self.assertEqual(result["status"], status)
                self.assertFalse(result["all_pass"])
                self.assertEqual(result["latencies_us"], {})

    def test_nonzero_exit_retains_bounded_diagnostic(self):
        result = self.evaluate("nonzero")
        self.assertEqual(result["returncode"], 7)
        self.assertEqual(result["error"], "Evaluator exited with code 7")
        self.assertLessEqual(len(result["diagnostic"]), 4000)
        self.assertTrue(result["diagnostic"].endswith("CPU simulated compiler error"))
        self.assertGreater((self.root / "nonzero-record/evaluation.log").stat().st_size, 4000)

    def test_nonfinite_failed_output_error_does_not_discard_correctness_verdict(self):
        result = self.evaluate("incorrect_nan")
        self.assertEqual(result["status"], "incorrect")
        self.assertFalse(result["all_pass"])
        self.assertEqual(result["latencies_us"], {})
        output = result["raw_result"]["shapes"]["small"]["checks"][0]["outputs"][0]
        self.assertIsNone(output["max_abs_error"])
        self.assertEqual(output["nonfinite_max_abs_error"], "NaN")
        self.assertIn("NaN", (self.root / "incorrect_nan-record/evaluation.json").read_text())

    def test_profile_one_shape_uses_search_seeds_and_never_produces_a_score(self):
        result = self.profile()
        self.assertEqual(result["profile_status"], "collected")
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["all_pass"])
        self.assertEqual(result["latencies_us"], {})
        self.assertEqual(list(result["raw_result"]["shapes"]), ["large"])
        self.assertEqual(result["raw_result"]["observed_seeds"], "0,1")
        record = self.root / "ok-profile"
        invocation = json.loads((record / "invocation.json").read_text())
        self.assertEqual(invocation["shape_ids"], ["large"])
        self.assertEqual(invocation["command"][1:9], ["--profile-from-start", "off", "--target-processes", "all",
                                                       "--set", "basic", "--launch-count", "8"])
        self.assertEqual(invocation["import_command"][-3:], ["--csv", "--page", "details"])
        self.assertEqual(result["profile_artifacts"], {"csv": "profile.csv", "report": "profile.ncu-rep",
                                                      "log": "evaluation.log", "import_log": "profile-import.log"})
        self.assertIn('"fake_kernel","Duration","1.00"', (record / "profile.csv").read_text())
        self.assertEqual(json.loads((record / "normalized.json").read_text()), result)

    def test_profile_distinguishes_incorrect_candidate_from_collection_failure(self):
        incorrect = self.profile("incorrect")
        self.assertEqual(incorrect["profile_status"], "not_collected_incorrect")
        self.assertFalse(incorrect["all_pass"])
        self.assertNotIn("csv", incorrect["profile_artifacts"])
        for behavior, error in (("missing_report", "NCU did not produce a profile report"),
                                ("bad_import", "NCU report import exited with code 9"),
                                ("empty_csv", "NCU did not export metric rows")):
            with self.subTest(behavior=behavior):
                result = self.profile(behavior)
                self.assertEqual(result["profile_status"], "collection_failed")
                self.assertEqual(result["status"], "error")
                self.assertTrue(result["all_pass"])
                self.assertEqual(result["latencies_us"], {})
                self.assertEqual(result["error"], error)
                if behavior == "bad_import":
                    self.assertEqual(result["diagnostic"], "CPU simulated NCU import error")

    def test_evaluator_managed_profile_uses_trusted_report_path_and_locked_import(self):
        config = self.profile_config()
        config["profile"]["capture"] = "evaluator"
        fake_ncu = self.root / "fake ncu.py"
        fake_ncu.write_text(FAKE_NCU)
        destination = self.root / "managed-profile"
        gpu_steps = []

        def start(command, cwd, log, **kwargs):
            gpu_steps.append(command)
            with_lock = _GlobalLock(self.root / "shared.lock")
            with_lock.open()
            try:
                self.assertFalse(with_lock.try_acquire())
            finally:
                with_lock.close()
            if command[0] == config["profile"]["ncu"]:
                command = [sys.executable, str(fake_ncu), *command[1:]]
            return _ProcessTree(command, cwd, log, **kwargs)

        with patch("shape_harness.evaluation._ProcessTree", side_effect=start):
            result = CommandEvaluator(config, ["small", "large"]).profile(self.source, destination, "large")
        self.assertEqual(result["profile_status"], "collected")
        self.assertEqual(gpu_steps[0][0], sys.executable)
        report = str(destination / "profile.ncu-rep")
        self.assertEqual(gpu_steps[0][-6:], ["--ncu", config["profile"]["ncu"], "--ncu-launch-cap", "8", "--ncu-report", report])
        self.assertEqual(gpu_steps[1][1:], ["--import", report, "--csv", "--page", "details"])

    def test_phased_managed_profile_import_respects_configured_gpu_lock(self):
        config = self.profile_config()
        config["profile"]["capture"] = "evaluator"
        config["prepare_before_gpu_lock"] = True
        fake_ncu = self.root / "fake ncu.py"
        fake_ncu.write_text(FAKE_NCU)
        started = []

        def start(command, cwd, log, **kwargs):
            started.append(command)
            other = _GlobalLock(self.root / "shared.lock")
            other.open()
            importing = command[0] == config["profile"]["ncu"]
            try:
                self.assertEqual(other.try_acquire(), not (hold_through_import and importing))
            finally:
                other.close()
            if command[0] == config["profile"]["ncu"]:
                command = [sys.executable, str(fake_ncu), *command[1:]]
            return _ProcessTree(command, cwd, log, **kwargs)

        for hold_through_import in (False, True):
            with self.subTest(hold_through_import=hold_through_import):
                started.clear()
                from shape_harness.release_evaluator import ProfileCommandEvaluator
                evaluator_class = ProfileCommandEvaluator if hold_through_import else CommandEvaluator
                with patch("shape_harness.evaluation._ProcessTree", side_effect=start):
                    result = evaluator_class(config, ["small", "large"]).profile(
                        self.source, self.root / f"phased-profile-{hold_through_import}", "large")
                self.assertEqual(result["profile_status"], "collected")
                self.assertGreater(result["preparation_seconds"], 0)
                self.assertIn("--gpu-permit", started[0])
                self.assertEqual(started[1][1], "--import")

    def test_profile_preserves_valid_correctness_verdict_on_nonzero_ncu_exit(self):
        for behavior, status, profile_status, passed in (
            ("exit_incorrect", "incorrect", "not_collected_incorrect", False),
            ("exit_correct", "error", "collection_failed", True),
            ("exit_conflicting", "error", "collection_failed", False),
        ):
            with self.subTest(behavior=behavior):
                result = self.profile(behavior)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["profile_status"], profile_status)
                self.assertIs(result["all_pass"], passed)
                self.assertEqual(result["returncode"], 8)
                self.assertEqual(result["diagnostic"], "CPU simulated nonzero NCU exit")
                self.assertEqual(result["latencies_us"], {})
                self.assertNotIn("csv", result["profile_artifacts"])

    def test_profile_rejects_disabled_or_out_of_workload_requests(self):
        for config, shape in ((self.config(), "large"), (self.profile_config(), "other")):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                CommandEvaluator(config, ["small", "large"]).profile(self.source, self.root / "invalid", shape)
        self.assertFalse((self.root / "invalid").exists())

    def test_missing_command_fails_and_releases_lock(self):
        result = self.evaluate(command=[str(self.root / "missing-executable")])
        self.assertEqual(result["status"], "error")
        lock = _GlobalLock(self.root / "shared.lock")
        lock.open()
        try:
            self.assertTrue(lock.try_acquire())
        finally:
            lock.close()

    def test_record_collision_preserves_prior_artifacts(self):
        record = self.root / "prior"
        record.mkdir()
        invocation = record / "invocation.json"
        invocation.write_text('"untouched"')
        with self.assertRaises(FileExistsError):
            CommandEvaluator(self.config(), ["small", "large"]).evaluate(self.source, record)
        self.assertEqual(invocation.read_text(), '"untouched"')
        self.assertFalse((record / "normalized.json").exists())

    def test_cancel_while_queued_exposes_live_queue_and_never_executes(self):
        holder = _GlobalLock(self.root / "shared.lock")
        holder.open()
        self.assertTrue(holder.try_acquire())
        evaluator = CommandEvaluator(self.config(), ["small", "large"])
        returned = []
        worker = threading.Thread(target=lambda: returned.append(evaluator.evaluate(self.source, self.root / "queued")))
        try:
            worker.start()
            deadline = time.monotonic() + 3
            while evaluator.queue_seconds() < 0.1 and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertGreaterEqual(evaluator.queue_seconds(), 0.1)
            evaluator.cancel()
            worker.join(timeout=3)
            self.assertFalse(worker.is_alive())
            self.assertFalse(returned[0]["all_pass"])
            self.assertGreater(returned[0]["queue_seconds"], 0.08)
            self.assertEqual(returned[0]["gpu_seconds"], 0)
            self.assertFalse((self.root / "queued/evaluation.json").exists())
        finally:
            evaluator.cancel()
            holder.close()
            worker.join(timeout=3)

    def test_queue_timeout_is_separate_from_execution_timeout(self):
        holder = _GlobalLock(self.root / "shared.lock")
        holder.open()
        self.assertTrue(holder.try_acquire())
        try:
            result = self.evaluate(queue_timeout_seconds=0.12)
            self.assertEqual(result["status"], "timeout")
            self.assertEqual(result["gpu_seconds"], 0)
            self.assertGreaterEqual(result["queue_seconds"], 0.12)
        finally:
            holder.close()

    def test_cpu_preparation_precedes_queue_and_gpu_permission(self):
        holder = _GlobalLock(self.root / "shared.lock")
        holder.open()
        self.assertTrue(holder.try_acquire())
        events = self.root / "phase-events.jsonl"
        record = self.root / "phases"
        config = self.config(prepare_before_gpu_lock=True)
        config["command"] += ["--prepare-sleep", "0.4", "--events", str(events)]
        evaluator = CommandEvaluator(config, ["small", "large"])
        returned = []
        worker = threading.Thread(target=lambda: returned.append(evaluator.evaluate(self.source, record)))
        worker.start()
        try:
            deadline = time.monotonic() + 4
            while not events.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(events.exists(), "CPU preparation should start while GPU is already occupied")
            self.assertEqual(evaluator.queue_seconds(), 0)
            while evaluator.queue_seconds() < 0.08 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(evaluator.queue_seconds(), 0.08)
            self.assertTrue((record / "gpu-ready").is_file())
            self.assertFalse((record / "gpu-permit").exists())
            self.assertFalse((record / "evaluation.json").exists())
            holder.close()
            worker.join(timeout=4)
            self.assertFalse(worker.is_alive())
            self.assertEqual(returned[0]["status"], "ok")
            self.assertGreaterEqual(returned[0]["preparation_seconds"], 0.4)
            self.assertGreaterEqual(returned[0]["queue_seconds"], 0.08)
            self.assertEqual([json.loads(row)["kind"] for row in events.read_text().splitlines()],
                             ["prepare", "start", "end"])
        finally:
            evaluator.cancel()
            holder.close()
            worker.join(timeout=4)

    def test_phased_preparation_failure_never_grants_gpu(self):
        result = self.evaluate("prepare_error", prepare_before_gpu_lock=True)
        record = self.root / "prepare_error-record"
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["returncode"], 4)
        self.assertEqual(result["gpu_seconds"], 0)
        self.assertEqual(result["queue_seconds"], 0)
        self.assertFalse((record / "gpu-permit").exists())

    def test_cancel_prepared_evaluator_waiting_for_gpu(self):
        holder = _GlobalLock(self.root / "shared.lock")
        holder.open()
        self.assertTrue(holder.try_acquire())
        record = self.root / "cancel-prepared"
        evaluator = CommandEvaluator(self.config(prepare_before_gpu_lock=True), ["small", "large"])
        returned = []
        worker = threading.Thread(target=lambda: returned.append(evaluator.evaluate(self.source, record)))
        worker.start()
        try:
            deadline = time.monotonic() + 4
            while evaluator.queue_seconds() < 0.05 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertGreaterEqual(evaluator.queue_seconds(), 0.05)
            evaluator.cancel()
            worker.join(timeout=4)
            self.assertFalse(worker.is_alive())
            self.assertEqual(returned[0]["error"], "Evaluation cancelled before execution")
            self.assertEqual(returned[0]["gpu_seconds"], 0)
            self.assertFalse((record / "gpu-permit").exists())
            self.assertFalse((record / "evaluation.json").exists())
        finally:
            evaluator.cancel()
            holder.close()
            worker.join(timeout=4)

    def test_quick_check_only_selected_shape_and_first_seed(self):
        config = self.config(quick_check=True, prepare_before_gpu_lock=True)
        config["command"] += ["--mode", "evaluate"]
        evaluator = CommandEvaluator(config, ["small", "large"])
        workload = "af45d0af-cca6-4fdb-9f59-a5fd003de55a"
        record = self.root / "quick-check"
        result = evaluator.check(self.source, record, "large", workload)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["all_pass"])
        self.assertEqual(result["latencies_us"], {})
        self.assertEqual(result["raw_result"]["mode"], "check")
        self.assertEqual(result["raw_result"]["observed_seeds"], "0")
        self.assertEqual(list(result["raw_result"]["shapes"]), ["large"])
        invocation = json.loads((record / "invocation.json").read_text())
        self.assertEqual(invocation["workload"], workload)
        self.assertEqual(invocation["seeds"], [0])
        with self.assertRaisesRegex(ValueError, "canonical UUID"):
            evaluator.check(self.source, self.root / "bad-check", "large", "not-a-uuid")

    def test_time_only_waits_for_lock_and_runs_without_per_evaluation_deadlines(self):
        config = self.config(budget_mode="time_only", timeout_seconds=None)
        config["command"] += ["--sleep", "0.1"]
        evaluator = CommandEvaluator(config, ["small", "large"])
        self.assertIsNone(evaluator.timeout)
        self.assertIsNone(evaluator.queue_timeout)
        holder = _GlobalLock(self.root / "shared.lock")
        holder.open()
        self.assertTrue(holder.try_acquire())
        returned = []
        worker = threading.Thread(target=lambda: returned.append(evaluator.evaluate(self.source, self.root / "time-only")))
        worker.start()
        try:
            deadline = time.monotonic() + 3
            while evaluator.queue_seconds() < .1 and time.monotonic() < deadline:
                time.sleep(.02)
        finally:
            holder.close()
        try:
            worker.join(timeout=4)
            self.assertFalse(worker.is_alive())
            self.assertEqual(returned[0]["status"], "ok")
            self.assertGreaterEqual(returned[0]["queue_seconds"], .1)
        finally:
            evaluator.cancel()
            worker.join(timeout=3)

    def test_cancel_reset_requires_idle_and_then_allows_reuse(self):
        holder = _GlobalLock(self.root / "shared.lock")
        holder.open()
        self.assertTrue(holder.try_acquire())
        evaluator = CommandEvaluator(self.config(), ["small", "large"])
        returned = []
        worker = threading.Thread(target=lambda: returned.append(evaluator.evaluate(self.source, self.root / "cancelled")))
        try:
            worker.start()
            deadline = time.monotonic() + 3
            while evaluator.queue_seconds() < 0.05 and time.monotonic() < deadline:
                time.sleep(0.01)
            with self.assertRaises(RuntimeError):
                evaluator.reset_cancelled()
            evaluator.cancel()
            worker.join(timeout=3)
            self.assertFalse(worker.is_alive())
            self.assertFalse(returned[0]["all_pass"])
        finally:
            evaluator.cancel()
            holder.close()
            worker.join(timeout=3)
        evaluator.reset_cancelled()
        self.assertEqual(evaluator.evaluate(self.source, self.root / "after-reset")["status"], "ok")

    def test_timeout_kills_descendants(self):
        marker = self.root / "child-survived.txt"
        config = self.config("child", timeout_seconds=0.35)
        config["command"] += ["--marker", str(marker)]
        result = CommandEvaluator(config, ["small", "large"]).evaluate(self.source, self.root / "timeout")
        self.assertEqual(result["status"], "timeout")
        time.sleep(1.5)
        self.assertFalse(marker.exists(), "Timed-out evaluator descendant survived")

    def test_normal_completion_also_cleans_background_descendants(self):
        marker = self.root / "orphan-survived.txt"
        config = self.config("orphan")
        config["command"] += ["--marker", str(marker)]
        result = CommandEvaluator(config, ["small", "large"]).evaluate(self.source, self.root / "orphan")
        self.assertEqual(result["status"], "ok")
        time.sleep(1.5)
        self.assertFalse(marker.exists(), "Completed evaluator left a live background child")

    def test_two_processes_share_the_same_lock(self):
        events = self.root / "events.jsonl"
        config = self.config()
        config["command"] += ["--events", str(events), "--sleep", "0.35"]
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(config))
        worker_code = """import json, sys
from pathlib import Path
from shape_harness.evaluation import CommandEvaluator
c=json.loads(Path(sys.argv[1]).read_text())
r=CommandEvaluator(c,['small','large']).evaluate(Path(sys.argv[2]),Path(sys.argv[3]))
Path(sys.argv[4]).write_text(json.dumps(r))
"""
        processes = []
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            for i in range(2):
                processes.append(subprocess.Popen([sys.executable, "-c", worker_code, str(config_path),
                                                  str(self.source), str(self.root / f"worker-{i}"), str(self.root / f"out-{i}.json")],
                                                 cwd=Path(__file__).resolve().parent.parent,
                                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags))
            for process in processes:
                stdout, stderr = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 0, (stdout, stderr))
            rows = [json.loads(line) for line in events.read_text().splitlines()]
            rows.sort(key=lambda row: row["at"])
            self.assertEqual([row["kind"] for row in rows], ["start", "end", "start", "end"])
            results = [json.loads((self.root / f"out-{i}.json").read_text()) for i in range(2)]
            self.assertTrue(all(row["all_pass"] for row in results))
            self.assertGreater(max(row["queue_seconds"] for row in results), 0.2)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)

    def test_config_and_schema_checks(self):
        for extra in ({"global_gpu_lock": "relative.lock"}, {"timeout_seconds": 0},
                      {"queue_timeout_seconds": float("nan")}, {"search_seeds": [0, 0]},
                      {"command": "python fake.py"}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                CommandEvaluator(self.config(**extra), ["small", "large"])
        self.assertEqual(normalize_result({"mode": "evaluate", "all_pass": True,
                                          "shapes": {}, "returncode": 7}, ["small"])[0], "error")


if __name__ == "__main__":
    unittest.main()
