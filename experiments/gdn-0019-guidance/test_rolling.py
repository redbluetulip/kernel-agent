from concurrent.futures import Future
import time
import unittest
from unittest.mock import patch

import rolling


class RollingTests(unittest.TestCase):
    def test_slots_and_final_barrier(self):
        jobs = {}
        starts = []
        frames = []
        def submit(label):
            starts.append((step, label))
            jobs[label] = Future()
            return jobs[label]
        def predecessor():
            nonlocal step
            step += 1
            if step == 5:
                for job in jobs.values():
                    job.set_result({"status": "awaiting_validation"})
            n = [3, 2, 2, 1, 1, 0, 0][step]
            rows = {i: dict(run_status="awaiting_validation", search_process={} if i < n else
                            dict(finished_unix=1, resulting_status="awaiting_validation")) for i in range(5)}
            return dict(jobs=rows, status="search" if n else "final"), step == 6
        step = -1
        with patch.object(rolling.q, "predecessor", side_effect=predecessor), \
             patch.object(rolling.c, "transport_status", return_value={"ready":True}), \
             patch.object(rolling.time, "sleep"):
            rolling.schedule({"slot_order":["A","B"]}, submit,
                             lambda phase, **kw: frames.append((phase, kw["reserved_search_slots"])), time.time())
        self.assertEqual(starts, [(1, "A"), (3, "B")])
        self.assertEqual(step, 6)
        self.assertEqual([n for _, n in frames], [3,3,3,3,3,0,0])
        self.assertEqual(frames[5][0], "waiting_fyp_finals")

    def test_unresolved(self):
        with self.assertRaises(RuntimeError):
            rolling.occupied(dict(jobs={"kda":dict(search_process=dict(finished_unix=1, resulting_status="failed"))}))


if __name__ == "__main__":
    unittest.main()
