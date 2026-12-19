"""CPU regression coverage for resident-only cache warm-up."""

import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import justgoal_worker as worker

if importlib.util.find_spec("torch") is not None:
    import justgoal_cache_resident as resident
else:
    with patch.dict(sys.modules, {"torch": SimpleNamespace(no_grad=lambda: lambda function: function)}):
        import justgoal_cache_resident as resident


class ResidentWarmupTest(unittest.TestCase):
    def test_staged_size_matches_worker_file_with_no_tensor_creation(self):
        definition = {
            "axes": {"d": {"type": "const", "value": 3}},
            "inputs": {"é": {"dtype": "int32", "shape": ["n", "d"]},
                       "s": {"dtype": "int32", "shape": []}},
        }
        row = {"axes": {"n": 4}}
        tensors = {name: SimpleNamespace(dtype="torch.int32", shape=dims,
                                        numel=lambda size=size: size, element_size=lambda: 4)
                   for name, dims, size in (("é", (4, 3), 12), ("s", (), 1))}
        empty = Mock(return_value=SimpleNamespace(element_size=lambda: 4))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "worker.safetensors"
            with patch.object(worker, "_byte_view", side_effect=lambda t: memoryview(bytes(t.numel() * 4))):
                worker._stage_file(path, tensors)
            with patch.object(resident, "torch", SimpleNamespace(empty=empty, int32="int32")):
                predicted = resident._staged_size(definition, row, tuple(tensors))
            self.assertEqual(predicted, path.stat().st_size)
        empty.assert_called_with((0,), dtype="int32", device="cpu")

    def test_hot_gdn_returns_without_opening_lock_or_building(self):
        cache = Mock(identity="gdn")
        inputs = resident.PlannedInputs(cache, {"shape": ["a"]}, [0, 1], "warm-cache", {"a": {"uuid": "a"}})
        summary = resident.warm_resident(Mock(open=Mock(side_effect=AssertionError("opened GPU lock"))), inputs)
        self.assertFalse(summary["gpu_lock_acquired"])
        self.assertEqual(summary["gpu_queue_seconds"], 0)
        self.assertEqual(summary["gpu_seconds"], 0)
        self.assertEqual(summary["cache"]["first_use_hits"], 2)
        cache.build.assert_not_called()

    def test_compact_warms_partial_input_and_skips_overflow_on_repeat(self):
        rows = {uuid: {"uuid": uuid} for uuid in ("warm", "fit", "overflow", "needs-oracle")}
        ready = SimpleNamespace(scratch=False)
        stored = {"warm", "needs-oracle"}
        oracles = {"warm"}
        active = False

        def find(row, seed, *, with_oracle):
            self.assertEqual(seed, 0)
            uuid = row["uuid"]
            if uuid in stored and (not with_oracle or uuid in oracles):
                return ready

        def build(row, seed, *, with_oracle):
            self.assertTrue(active)
            self.assertTrue(with_oracle)
            uuid = row["uuid"]
            self.assertNotEqual(uuid, "overflow")
            stored.add(uuid)
            oracles.add(uuid)
            return ready

        def acquire(*_):
            nonlocal active
            active = True

        cache = Mock(identity="moe", max_bytes=100, find=Mock(side_effect=find), build=Mock(side_effect=build))
        cache._resident_bytes.side_effect = lambda: 90 + (10 if "fit" in stored else 0)

        def input_bytes(cache, row, seed):
            return 0 if cache.find(row, seed, with_oracle=False) else 10

        def new_inputs():
            return resident.StrictInputs(cache, {"shape": list(rows)}, [0], "warm-cache", rows)

        with TemporaryDirectory() as directory:
            scratch = Path(directory)
            lock = scratch / "gpu.lock"
            lock.touch()
            flock = Mock(LOCK_EX=1, flock=Mock(side_effect=acquire))
            with (patch.dict(sys.modules, {"fcntl": flock}), patch.object(resident, "_reap_scratch"),
                  patch.object(resident, "_disable_tf32"),
                  patch.object(resident, "time", SimpleNamespace(monotonic=Mock(side_effect=[1.0, 2.0, 5.0]))),
                  patch.object(resident, "_additional_input_bytes", side_effect=input_bytes)):
                first = resident.warm_resident(lock, new_inputs(), scratch=scratch)
                self.assertTrue(first["gpu_lock_acquired"])
                self.assertEqual(first["gpu_queue_seconds"], 1)
                self.assertEqual(first["gpu_seconds"], 3)
                self.assertEqual(first["cache"]["built"], 2)
                self.assertEqual(first["cache"]["overflow_skipped"], 1)
                second = resident.warm_resident(lock, new_inputs(), scratch=scratch)
            self.assertFalse(second["gpu_lock_acquired"])
            self.assertEqual(second["cache"]["built"], 0)
            self.assertEqual(second["cache"]["overflow_skipped"], 1)
            self.assertEqual(oracles, {"warm", "fit", "needs-oracle"})
            flock.flock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
