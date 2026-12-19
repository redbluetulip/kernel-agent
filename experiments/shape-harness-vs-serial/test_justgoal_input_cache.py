"""CPU-only tests of the trusted JustGoal input cache and publication contract."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import justgoal_input_cache as cache_module


class InputCacheTest(unittest.TestCase):
    def setUp(self):
        cleanup = ExitStack()
        self.addCleanup(cleanup.close)
        directory = cleanup.enter_context(TemporaryDirectory())
        self.base = Path(directory)
        self.asset = self.base / "original.safetensors"
        self.asset.write_bytes(b"captured inputs")
        self.key = "capture/original.safetensors"
        self.row = {"uuid": "fixture-uuid", "inputs": {
            "q": {"type": "safetensors", "path": "./" + self.key},
            "scale": {"type": "scalar", "value": 2},
        }}
        self.selection = SimpleNamespace(
            task_id="gdn_fwd", reference_mode="original", by_uuid={self.row["uuid"]: self.row},
            definition={"inputs": {"q": {}, "scale": {}}},
            assets={self.key: self.asset},
            provenance={"captured_tensors": {self.key: {
                "size": self.asset.stat().st_size, "sha256": self.digest(self.asset.read_bytes()),
            }}},
        )
        self.load = Mock(side_effect=lambda _selection, _row, seed: {"q": f"tensor-{seed}", "scale": 2})
        self.oracle = Mock()
        self.oracle.expected.side_effect = lambda uuid, seed, inputs: [uuid, seed, inputs["q"]]
        cleanup.enter_context(patch.object(cache_module, "_input_parts", self.split))
        self.stage = cleanup.enter_context(patch.object(cache_module, "_stage_file", side_effect=self.stage_file))
        self.read = cleanup.enter_context(patch.object(cache_module, "_read_staged", side_effect=self.read_file))
        cleanup.enter_context(patch.object(cache_module, "_save_expected", side_effect=self.save_expected))

    @staticmethod
    def digest(data):
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def split(inputs):
        return {"q": inputs["q"]}, {"scale": inputs["scale"]}

    @classmethod
    def stage_file(cls, path, tensors):
        path.write_text(json.dumps(tensors), encoding="utf-8")
        return {name: cls.digest(value.encode("utf-8")) for name, value in tensors.items()}

    @staticmethod
    def read_file(path, names, scalars):
        tensors = json.loads(path.read_text(encoding="utf-8"))
        return {name: scalars[name] if name in scalars else tensors[name] for name in names}

    @staticmethod
    def save_expected(path, expected):
        path.write_text(json.dumps(expected), encoding="utf-8")

    def cache(self, phase="search", identity=None):
        return cache_module.InputCache(self.base / "cache", self.selection, self.base, phase=phase,
                                       load_inputs_fn=self.load, oracle=self.oracle, identity=identity)

    def test_warm_case_skips_asset_hash_and_reuses_staged_bytes_for_oracle(self):
        cache = self.cache()
        self.assertIsNone(cache.find(self.row, 0))
        staged = cache.build(self.row, 0)
        self.assertIsNone(staged.expected_path)
        self.assertIsNone(cache.find(self.row, 0, with_oracle=True))
        self.assertEqual(staged.snapshots, {"q": self.digest(b"tensor-0")})
        self.assertEqual(staged.scalars, {"scale": 2})

        with patch.object(cache_module, "_sha256", side_effect=AssertionError("unexpected hash")):
            extended = cache.build(self.row, 0, with_oracle=True)
            self.assertEqual(cache.find(self.row, 0, with_oracle=True), extended)
        self.assertEqual(extended.input_path, staged.input_path)
        self.assertEqual(json.loads(extended.expected_path.read_text(encoding="utf-8")),
                         [self.row["uuid"], 0, "tensor-0"])
        self.load.assert_called_once_with(self.selection, self.row, 0)
        self.stage.assert_called_once()
        self.read.assert_called_once()
        self.oracle.expected.assert_called_once()

    def test_oracle_warm_load_uses_cpu_and_lazy_tensor_storage(self):
        cached = self.cache().build(self.row, 0, with_oracle=True)
        load = Mock(return_value=("fixture",))
        with patch.dict(sys.modules, {"torch": SimpleNamespace(load=load)}):
            self.assertEqual(cache_module.load_expected(cached), ("fixture",))
        load.assert_called_once_with(cached.expected_path, map_location="cpu", weights_only=True, mmap=True)

    def test_native_oracle_writer_is_reused_without_reserialization(self):
        class NativeOracle:
            def __init__(self, _selection, _reference, root, _qualification_root):
                self.root = root

            def expected(self, uuid, seed, inputs):
                (self.root / f"{uuid}-{seed}.pt").write_text(inputs["q"], encoding="utf-8")

        evaluator = SimpleNamespace(Oracle=NativeOracle, reference_for=lambda *_: None)
        cache = cache_module.InputCache(self.base / "cache", self.selection, self.base, phase="search",
                                        load_inputs_fn=self.load)
        with patch.dict(sys.modules, {"justgoal_evaluator": evaluator}):
            case = cache.build(self.row, 1, with_oracle=True)
        self.assertEqual(case.expected_path.read_text(encoding="utf-8"), "tensor-1")
        self.assertEqual(sorted(p.name for p in case.expected_path.parent.iterdir()),
                         ["expected.pt", "receipt.json"])

    def test_gdn_capture_alias_does_not_cross_phase_or_runtime_identity(self):
        search = self.cache("search")
        final = self.cache("final")
        zero = search.build(self.row, 0, with_oracle=True)
        self.assertEqual(search.find(self.row, 101, with_oracle=True), zero)
        self.assertIsNone(final.find(self.row, 101))
        final_case = final.build(self.row, 101, with_oracle=True)
        self.assertEqual(final_case, final.find(self.row, 0, with_oracle=True))
        self.assertNotEqual(zero.input_path, final_case.input_path)
        self.assertIsNone(self.cache(identity={"driver": "other"}).find(self.row, 0))
        self.assertEqual([call.args[-1] for call in self.load.call_args_list], [0, 0])
        self.assertEqual([call.args[1] for call in self.oracle.expected.call_args_list], [0, 0])

    def test_random_row_does_not_alias_distinct_input_seeds(self):
        row = {"uuid": self.row["uuid"], "inputs": {"q": {"type": "random"},
                                                      "scale": {"type": "scalar", "value": 2}}}
        self.selection.by_uuid[row["uuid"]] = row
        final = self.cache("final")
        self.assertIsNone(final.find(row, 101))
        zero = final.build(row, 0)
        heldout = final.build(row, 101, with_oracle=True)
        self.assertNotEqual(zero.input_path, heldout.input_path)
        self.load.assert_called_with(self.selection, row, 101)
        self.oracle.expected.assert_called_once_with(row["uuid"], 0, {"q": "tensor-101", "scale": 2})

    def test_hash_mismatch_prevents_build_even_if_capture_size_is_unchanged(self):
        cache = self.cache()
        self.asset.write_bytes(b"*" * self.asset.stat().st_size)
        with self.assertRaisesRegex(ValueError, "Captured JustGoal tensor file changed"):
            cache.build(self.row, 0, with_oracle=True)
        self.assertIsNone(cache.find(self.row, 0))
        self.load.assert_not_called()
        self.oracle.expected.assert_not_called()

    def test_failed_oracle_can_be_retried_without_replacing_input(self):
        cache = self.cache()
        self.oracle.expected.side_effect = RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            cache.build(self.row, 1, with_oracle=True)
        original = cache.find(self.row, 1)
        self.assertIsNotNone(original)
        self.assertIsNone(cache.find(self.row, 1, with_oracle=True))
        self.oracle.expected.side_effect = None
        self.oracle.expected.return_value = ["retry"]
        recovered = cache.build(self.row, 1, with_oracle=True)
        self.assertEqual(original.input_path, recovered.input_path)
        self.assertEqual(json.loads(recovered.expected_path.read_text(encoding="utf-8")), ["retry"])
        self.stage.assert_called_once()
        self.assertEqual(list(cache.root.glob("**/.pending-*")), [])

    def test_published_artifact_size_change_fails_closed(self):
        cache = self.cache()
        case = cache.build(self.row, 0)
        case.input_path.chmod(0o600)
        case.input_path.write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "Invalid published input cache entry"):
            cache.find(self.row, 0)

    def test_concurrent_writers_publish_one_immutable_case(self):
        caches = (self.cache(), self.cache())
        barrier = Barrier(2)

        def stage(path, tensors):
            barrier.wait(timeout=5)
            return self.stage_file(path, tensors)

        self.stage.side_effect = stage
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(lambda cache: cache.build(self.row, 0), caches)
        self.assertEqual(first, second)
        self.assertEqual(self.stage.call_count, 2)
        self.assertEqual(list(caches[0].root.glob("**/.pending-*")), [])


if __name__ == "__main__":
    unittest.main()
