"""Exercise the real queue loop with synthetic predecessor records and fake children."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import queue_after_fyp as q


class QueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        paths = patch.multiple(q, HERE=root, QUEUE=root / "queue", BATCH=root / "batch",
                               FINAL=root / "final", DISPATCH=root / "dispatch.lock")
        paths.start()
        self.addCleanup(paths.stop)
        q.DISPATCH.touch()
        self.view = dict(attempt=str(q.FINAL), source_attempt=str(q.SOURCE), status="complete",
                         updated_unix=time.time(), gpu_lock=str(q.GPU), operational_errors={},
                         jobs={k: dict(run_status="complete", final_process=dict(
                             finished_unix=time.time(), resulting_status="complete")) for k in q.KEEP})

    def test_gate(self):
        self.assertFalse(q.gate(dict(self.view, attempt=str(q.SOURCE), status="search")))
        self.assertFalse(q.gate(dict(self.view, attempt=str(q.SOURCE), status="failed")))
        self.assertFalse(q.gate(dict(self.view, status="final")))
        for change in [dict(status="interrupted"), dict(status="failed"), dict(operational_errors={"x": 1}),
                       dict(attempt="other"), dict(status="final", updated_unix=0), dict(jobs={})]:
            with self.assertRaises(RuntimeError):
                q.gate(dict(self.view, **change))
        row = self.view["jobs"]["kda-gdn_fwd"]
        row.update(run_status="awaiting_validation")
        with self.assertRaises(RuntimeError):
            q.gate(self.view)
        row.clear()
        row.update(run_status="no_valid_candidate", search_process=dict(
            finished_unix=time.time(), resulting_status="no_valid_candidate"))
        self.assertTrue(q.gate(self.view))

    def test_once_after_finals(self):
        for path in [q.BATCH, q.BATCH / "goal-kda", q.FINAL]:
            q.atomic_json(path / "status.json", self.view)
        q.atomic_json(q.BATCH / "goal-kda/status.json", dict(self.view, status="final"))
        def finish(_):
            self.assertFalse((q.QUEUE / "claimed").exists())
            self.assertFalse(child.called)
            q.atomic_json(q.BATCH / "goal-kda/status.json", self.view)
        def preflight(*args, **kwargs):
            q.atomic_json(q.QUEUE / "handoff-preflight.json", q.read_json(q.campaign.PREFLIGHT_REPORT))
        with patch.object(q.time, "sleep", side_effect=finish), \
             patch.object(q.campaign, "transport_status", return_value={"ready": True}), \
             patch.object(q.subprocess, "run", side_effect=preflight), \
             patch.object(q.subprocess, "Popen") as child:
            child.return_value.__enter__.return_value.poll.return_value = 1
            child.return_value.__enter__.return_value.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "Campaign exit"):
                q.follow()
            self.assertEqual(q.read_json(q.QUEUE / "status.json")["status"], "needs_review")
            with self.assertRaisesRegex(RuntimeError, "Already dispatched"):
                q.follow()
            child.assert_called_once()
            self.assertEqual(child.call_args.args[0], ["/bin/bash", "launch.sh", "--execute"])


if __name__ == "__main__":
    unittest.main()
