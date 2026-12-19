"""Scheduler tests use fake CPU CLI workers, never a model or GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from shape_harness.batch import build_plan, execute_batch, main, verify_complete
from shape_harness.config import load_config
from shape_harness.storage import RunLock, atomic_json, canonical_hash


WORKER = r'''
import argparse, json, math, os, sys, time
from pathlib import Path
from shape_harness.config import load_config
from shape_harness.storage import atomic_json, canonical_hash, snapshot, read_json
p=argparse.ArgumentParser()
p.add_argument('--config',required=True); p.add_argument('--run-dir',required=True)
p.add_argument('--execute',action='store_true'); p.add_argument('--resume',action='store_true')
p.add_argument('--phase',required=True,choices=['search','finalize'])
a=p.parse_args(); c=load_config(Path(a.config)); root=Path(a.run_dir); root.mkdir(parents=True,exist_ok=True)
def event(kind):
    with Path(c['test_events']).open('a') as f:
        f.write(json.dumps({'kind':kind,'phase':a.phase,'pid':os.getpid(),'at':time.monotonic(),'run':str(root),'resume':a.resume})+'\n')
event('start'); time.sleep(c.get('test_sleep',0.05))
if c.get('test_fail'): sys.exit(7)
if c.get('test_forge_complete'):
    atomic_json(root/'state.json',{'status':'complete','config_sha256':canonical_hash(c)})
    sys.exit(0)
source=Path(c['initial_candidates'][0]['source_dir'])
if a.phase=='search':
    m=snapshot(source,root/'selected/source'); digest=m['sha256']; ident='c-'+digest
    snapshot(source,root/'archive'/digest)
    candidate={'id':ident,'source_sha256':digest,'source_dir':'archive/'+digest}
    atomic_json(root/'config.json',c)
    atomic_json(root/'selection.json',{'candidate':candidate,'selected_before_final_validation':True})
    atomic_json(root/'state.json',{'status':'awaiting_validation','config_sha256':canonical_hash(c),'selected_id':ident,
                                  'candidates':[candidate],'validation':[],'pending_call':None,
                                  'pending_evaluations':[],'queue_seconds':0.0,'active_seconds':0.1,'used':{}})
    event('end'); sys.exit(0)
assert a.resume
state=read_json(root/'state.json'); assert state['status']=='awaiting_validation'
candidate=read_json(root/'selection.json')['candidate']; digest=candidate['source_sha256']; ident=candidate['id']
validation=[]
for i in range(c['validation']['repetitions']):
    record=root/'evaluations'/('e'+str(i)); snapshot(source,record/'source')
    latency={s:float(c['task']['reference_us'][s]) for s in c['task']['shape_ids']}
    outcome={'status':'ok','all_pass':True,'latencies_us':latency,'source_sha256':digest}
    atomic_json(record/'outcome.json',outcome)
    validation.append({'id':'e'+str(i),'record':str(record.relative_to(root)),'phase':'final',**outcome})
atomic_json(root/'config.json',c)
atomic_json(root/'selection.json',{'candidate':candidate,'selected_before_final_validation':True})
atomic_json(root/'final.json',{'selected_id':ident,'source_sha256':digest,'all_final_repetitions_pass':True,
                              'synthetic':True,'final_log_scores':[0]*len(validation),'final_geomean_speedup':1.0})
atomic_json(root/'state.json',{'status':'complete','config_sha256':canonical_hash(c),'selected_id':ident,
                              'candidates':[candidate],'validation':validation,'pending_call':None,
                              'pending_evaluations':[],'queue_seconds':0.0,'active_seconds':0.1,'used':{}})
event('end')
'''


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="shape-batch-test-")
        self.root = Path(self.temp.name)
        source = self.root / "initial"
        source.mkdir()
        (source / "candidate.py").write_text("# synthetic fixture\n")
        self.worker = self.root / "fake_cli.py"
        self.worker.write_text("import sys; sys.path.insert(0, " + repr(str(Path(__file__).resolve().parent.parent)) + ")\n" + WORKER)
        self.manifest = self.root / "jobs.json"
        self.events = self.root / "worker-events.jsonl"

    def tearDown(self):
        self.temp.cleanup()

    def config(self, **extra):
        value = {"version": 1, "task": {"id": "cpu-fixture", "description": "Synthetic infrastructure test",
                                            "shape_ids": ["a", "b"], "reference_us": {"a": 10, "b": 20}},
                 "initial_candidates": [{"source_dir": "initial", "family_id": "seed"}],
                 "agent": {"backend": "synthetic"}, "evaluator": {"kind": "synthetic"},
                 "validation": {"repetitions": 1},
                 "limits": {"max_tokens": 1000, "max_evaluations": 5, "max_agent_calls": 1,
                            "per_call_tokens": 1000, "per_call_evaluations": 2,
                            "max_active_seconds": 60, "max_wall_seconds": 120, "per_call_seconds": 20},
                 "test_events": str(self.events)}
        value.update(extra)
        return value

    def manifest_for(self, configs, workers=3):
        jobs = []
        for i, config in enumerate(configs):
            path = self.root / f"config-{i}.json"
            atomic_json(path, config)
            jobs.append({"id": f"job-{i}", "config": path.name, "run_dir": f"runs/job-{i}"})
        atomic_json(self.manifest, {"workers": workers, "jobs": jobs})
        return jobs

    def command(self, job, frozen_config):
        command = [sys.executable, str(self.worker), "--config", str(frozen_config),
                   "--run-dir", job["run_dir"], "--execute", "--phase", job["phase"]]
        if job["action"] == "resume" or job["phase"] == "finalize":
            command.append("--resume")
        return command

    def execute(self, **kwargs):
        return execute_batch(self.manifest, command_factory=self.command, poll_seconds=0.02,
                             interrupt_grace=0.2, **kwargs)

    def test_default_plan_is_read_only_and_never_spawns(self):
        self.manifest_for([self.config(), self.config()])
        before = sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*"))
        with patch("shape_harness.batch._ProcessTree", side_effect=AssertionError("Plan spawned process")):
            plan = build_plan(self.manifest)
        self.assertFalse(plan["execute"])
        self.assertEqual(plan["model_workers"], 3)
        self.assertEqual(plan["gpu_workers"], 1)
        self.assertEqual(before, sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*")))

    def test_workers_are_bounded(self):
        for count in (0, 4, True):
            self.manifest_for([self.config()], workers=count)
            with self.assertRaises(ValueError):
                build_plan(self.manifest)

    def test_duplicate_or_nested_run_paths_rejected(self):
        jobs = self.manifest_for([self.config(), self.config()])
        for path in (jobs[0]["run_dir"], jobs[0]["run_dir"] + "/nested"):
            jobs[1]["run_dir"] = path
            atomic_json(self.manifest, {"jobs": jobs})
            with self.assertRaises(ValueError):
                build_plan(self.manifest)

    def test_live_jobs_must_share_one_canonical_lock(self):
        configs = []
        for i in range(2):
            configs.append(self.config(agent={"backend": "codex", "model": "explicit-model", "effort": "medium"},
                                       evaluator={"kind": "command", "command": [sys.executable, str(self.worker)],
                                                  "global_gpu_lock": f"different-{i}.lock", "timeout_seconds": 1,
                                                  "queue_timeout_seconds": 2, "search_seeds": [0], "final_seeds": [101]}))
        self.manifest_for(configs)
        with self.assertRaisesRegex(ValueError, "same canonical"):
            build_plan(self.manifest)

    def test_three_workers_overlap_and_skip_completed_with_immutable_logs(self):
        self.manifest_for([self.config(test_sleep=0.4) for _ in range(4)], workers=3)
        output = self.execute()
        self.assertEqual(output["status"], "complete")
        self.assertEqual(len(output["finished"]), 4)
        self.assertEqual(len(output["searched"]), 4)
        rows = [json.loads(line) for line in self.events.read_text().splitlines()]
        active = maximum = 0
        for row in sorted(rows, key=lambda row: row["at"]):
            active += 1 if row["kind"] == "start" else -1
            maximum = max(active, maximum)
        self.assertEqual(maximum, 3)
        searches = [row for row in rows if row["phase"] == "search"]
        finals = [row for row in rows if row["phase"] == "finalize"]
        self.assertLess(max(row["at"] for row in searches), min(row["at"] for row in finals))
        active = final_max = 0
        for row in sorted(finals, key=lambda row: row["at"]):
            active += 1 if row["kind"] == "start" else -1
            final_max = max(active, final_max)
        self.assertEqual(final_max, 1)
        first_dir = Path(output["attempt_dir"])
        original = {p.relative_to(first_dir): p.read_bytes() for p in first_dir.rglob("*") if p.is_file()}
        second = self.execute()
        self.assertEqual(second["completed_skipped"], [f"job-{i}" for i in range(4)])
        self.assertEqual(second["finished"], {})
        self.assertNotEqual(first_dir, Path(second["attempt_dir"]))
        self.assertEqual(len(self.events.read_text().splitlines()), 16)
        self.assertTrue(all((first_dir / name).read_bytes() == data for name, data in original.items()))

    def test_failure_stops_new_dispatch_but_drains_running_job(self):
        self.manifest_for([self.config(test_sleep=0.3), self.config(test_fail=True, test_sleep=0.02), self.config()], workers=2)
        output = self.execute()
        self.assertEqual(output["status"], "failed")
        self.assertEqual(output["pending"], ["job-2"])
        self.assertIn("job-0", output["searched"])
        self.assertEqual(output["finished"], {})
        self.assertIn("job-1", output["failed"])
        rows = [json.loads(line) for line in self.events.read_text().splitlines()]
        self.assertFalse(any(row["run"].endswith("job-2") for row in rows))
        self.assertFalse(any(row["phase"] == "finalize" for row in rows))

    def test_cold_start_without_a_candidate_retains_failure_and_validates_other_job(self):
        cold = self.config(initial_candidates=[], initialization={"from_scratch": True})
        no_calls = {**cold, "limits": {**cold["limits"], "max_agent_calls": 0}}
        self.manifest_for([no_calls, cold], workers=1)
        result = execute_batch(self.manifest, poll_seconds=0.02)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["candidate_failures"], {"job-0": "no_valid_candidate"})
        self.assertEqual(set(result["finished"]), {"job-1"})
        self.assertEqual(result["validation_pending"], [])
        self.assertEqual([job["action"] for job in build_plan(self.manifest)["jobs"]],
                         ["no_valid_candidate", "completed_skipped"])
        path = self.root / "runs/job-0/final.json"
        summary = json.loads(path.read_text())
        summary["used"]["agent_calls"] += 1
        atomic_json(path, summary)
        with self.assertRaisesRegex(RuntimeError, "Inconsistent empty"):
            build_plan(self.manifest)

    def test_awaiting_validation_skips_search_and_respects_barrier(self):
        self.manifest_for([self.config(), self.config(test_sleep=0.15)], workers=2)
        plan = build_plan(self.manifest)
        job = {**plan["jobs"][0], "phase": "search"}
        frozen = self.root / "manual-frozen.json"
        atomic_json(frozen, job["_config"])
        completed = subprocess.run(self.command(job, frozen), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                                   timeout=10)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(build_plan(self.manifest)["jobs"][0]["action"], "awaiting_validation")
        output = self.execute()
        self.assertEqual(output["search_skipped"], ["job-0"])
        self.assertEqual(set(output["searched"]), {"job-1"})
        self.assertEqual(set(output["finished"]), {"job-0", "job-1"})
        rows = [json.loads(line) for line in self.events.read_text().splitlines()]
        self.assertEqual(sum(row["kind"] == "start" and row["phase"] == "search" and row["run"].endswith("job-0") for row in rows), 1)
        self.assertLess(max(row["at"] for row in rows if row["phase"] == "search"),
                        min(row["at"] for row in rows if row["phase"] == "finalize"))

    def test_exit_zero_without_completion_evidence_is_failure(self):
        self.manifest_for([self.config(test_forge_complete=True)])
        output = self.execute()
        self.assertEqual(output["status"], "failed")
        self.assertIsNotNone(output["failed"]["job-0"]["evidence_error"])

    def test_complete_tampering_and_config_change_are_not_skipped(self):
        self.manifest_for([self.config()])
        self.execute()
        selected = self.root / "runs/job-0/selected/source/candidate.py"
        selected.write_text("# tampered\n")
        with self.assertRaisesRegex(RuntimeError, "Selected source"):
            build_plan(self.manifest)
        config = self.config()
        config["limits"]["max_tokens"] = 999
        atomic_json(self.root / "config-0.json", config)
        with self.assertRaisesRegex(RuntimeError, "configuration"):
            build_plan(self.manifest)

    def test_partial_runs_require_explicit_resume_and_preserve_unknown_usage(self):
        self.manifest_for([self.config()])
        config = load_config(self.root / "config-0.json")
        root = self.root / "runs/job-0"
        state = {"config_sha256": canonical_hash(config), "status": "needs_recovery",
                 "pending_call": {"record": "calls/a"}}
        atomic_json(root / "state.json", state)
        with self.assertRaisesRegex(RuntimeError, "explicit --resume"):
            build_plan(self.manifest)
        with self.assertRaisesRegex(RuntimeError, "Unknown-cost"):
            build_plan(self.manifest, resume=True)
        atomic_json(root / "calls/a/agent-result.json", {"usage_known": False})
        with self.assertRaisesRegex(RuntimeError, "usage"):
            build_plan(self.manifest, resume=True)
        atomic_json(root / "calls/a/agent-result.json", {"usage_known": True, "usage_complete": True,
                    "usage": {"input_tokens": 20, "cached_input_tokens": 10, "output_tokens": 5}})
        self.assertEqual(build_plan(self.manifest, resume=True)["jobs"][0]["action"], "resume")

    def test_supervisor_lock_prevents_duplicate_scheduling(self):
        self.manifest_for([self.config()])
        plan = build_plan(self.manifest)
        with RunLock(Path(plan["state_dir"]) / "supervisor.lock"):
            with self.assertRaisesRegex(RuntimeError, "already owned"):
                self.execute()
        self.assertFalse(self.events.exists())

    def test_interrupt_cleans_running_process_and_keeps_partial_evidence(self):
        self.manifest_for([self.config(test_sleep=10)], workers=1)
        real_sleep = time.sleep
        called = False

        def interrupt_once(seconds):
            nonlocal called
            if not called:
                called = True
                real_sleep(0.15)
                raise KeyboardInterrupt()
            real_sleep(seconds)

        with patch("shape_harness.batch.time.sleep", side_effect=interrupt_once):
            with self.assertRaises(KeyboardInterrupt):
                self.execute()
        latest = json.loads((self.root / "jobs.batch/latest.json").read_text())
        state = json.loads((self.root / "jobs.batch" / latest["attempt"] / "status.json").read_text())
        self.assertEqual(state["status"], "interrupted")
        self.assertEqual(state["running"], {})
        self.assertEqual(state["interrupted_jobs"], ["job-0"])
        if self.events.exists():
            self.assertFalse(any(json.loads(line)["kind"] == "end" for line in self.events.read_text().splitlines()))


if __name__ == "__main__":
    unittest.main()
