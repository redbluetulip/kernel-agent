"""CPU-only coverage of exact DSA pack reuse and bounded MoE admission."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import justgoal_compact_cache as compact
import justgoal_input_cache as base


class CompactCacheTest(unittest.TestCase):
    def setUp(self):
        self.cleanup = ExitStack()
        self.addCleanup(self.cleanup.close)
        self.directory = Path(self.cleanup.enter_context(TemporaryDirectory()))
        self.loads = []
        self.oracle = Mock()
        self.oracle.expected.side_effect = lambda _uuid, _seed, inputs: tuple(inputs.items())
        self.cleanup.enter_context(patch.object(base, "_input_parts", self.split))
        self.cleanup.enter_context(patch.object(compact, "_input_parts", self.split))
        self.stage = self.cleanup.enter_context(patch.object(compact, "_stage_file", side_effect=self.stage_file))
        self.cleanup.enter_context(patch.object(compact, "_read_staged", side_effect=self.read_staged))
        self.cleanup.enter_context(patch.object(base, "_save_expected", side_effect=self.save_expected))

    @staticmethod
    def sha(data):
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def split(inputs):
        return {key: value for key, value in inputs.items() if key != "scale"}, {"scale": inputs["scale"]}

    @classmethod
    def stage_file(cls, path, tensors):
        path.write_text(json.dumps(tensors), encoding="utf-8")
        return {name: cls.sha(value.encode()) for name, value in tensors.items()}

    @staticmethod
    def read_staged(path, names, scalars):
        tensors = json.loads(path.read_text(encoding="utf-8"))
        return {name: scalars[name] if name in scalars else tensors[name] for name in names}

    @staticmethod
    def save_expected(path, values):
        path.write_text(json.dumps(values), encoding="utf-8")

    def selection(self, task_id):
        rows = {}
        assets = {}
        manifest = {}
        for uuid, tokens in (("a", 1), ("b", 1), ("c", 2)):
            path = self.directory / f"{uuid}.capture"
            path.write_bytes(uuid.encode())
            assets[path.name] = path
            manifest[path.name] = {"size": 1, "sha256": self.sha(uuid.encode())}
            rows[uuid] = {"uuid": uuid, "axes": {"tokens": tokens}, "inputs": {
                "kv": {"type": "random"},
                "indices": {"type": "safetensors", "path": "./" + path.name, "tensor_key": "indices"},
                "scale": {"type": "scalar", "value": 2},
            }}
        return SimpleNamespace(task_id=task_id, reference_mode="original", by_uuid=rows, assets=assets,
                               definition={"axes": {"width": {"type": "const", "value": 2}}, "inputs": {
                                   "kv": {}, "indices": {"dtype": "int32", "shape": ["tokens", "width"]}, "scale": {},
                               }},
                               provenance={"captured_tensors": manifest})

    def load(self, selection, row, seed):
        names = tuple(selection.definition["inputs"])
        self.loads.append((row["uuid"], seed, names))
        values = {"kv": f"{row['axes']['tokens']}-{seed}".ljust(300, "!"),
                  "indices": selection.assets[row["inputs"]["indices"]["path"].removeprefix("./")].read_text(),
                  "scale": 2}
        return {name: values[name] for name in names}

    def cache(self, selection, *, phase="search", max_bytes=2000):
        cache = compact.CompactInputCache(self.directory / "cache", selection, self.directory,
                                          phase=phase, scratch_root=self.directory / "scratch",
                                          max_bytes=max_bytes, load_inputs_fn=self.load, oracle=self.oracle)
        self.cleanup.callback(cache.close)
        return cache

    def test_dsa_reuses_same_axes_seed_random_draws_and_loads_distinct_captures(self):
        selection = self.selection("dsa_decode_fwd")
        cache = self.cache(selection)
        a, b, c = selection.by_uuid.values()
        first = cache.build(a, 0, with_oracle=True)
        second = cache.build(b, 0, with_oracle=True)
        other_shape = cache.build(c, 0)
        other_seed = cache.build(a, 1)
        self.assertEqual(first.input_paths[0], second.input_paths[0])
        self.assertNotEqual(first.input_paths[1], second.input_paths[1])
        self.assertNotEqual(first.input_paths[0], other_shape.input_paths[0])
        self.assertNotEqual(first.input_paths[0], other_seed.input_paths[0])
        self.assertEqual(self.loads, [("a", 0, ("kv", "indices", "scale")), ("b", 0, ("indices", "scale")),
                                      ("c", 0, ("kv", "indices", "scale")), ("a", 1, ("kv", "indices", "scale"))])
        self.assertEqual(first.snapshots["kv"], second.snapshots["kv"])
        self.assertNotEqual(first.snapshots["indices"], second.snapshots["indices"])
        self.assertEqual(dict(json.loads(second.expected_path.read_text(encoding="utf-8")))["indices"], "b")
        self.assertEqual(cache.find(b, 0, with_oracle=True), second)
        self.assertIsNone(self.cache(selection, phase="final").find(a, 0))

    def test_dsa_capture_is_verified_even_when_random_pack_is_already_available(self):
        selection = self.selection("dsa_decode_fwd")
        cache = self.cache(selection)
        a, b, _ = selection.by_uuid.values()
        cache.build(a, 0)
        selection.assets["b.capture"].write_bytes(b"!")
        with self.assertRaisesRegex(ValueError, "Captured JustGoal tensor file changed"):
            cache.build(b, 0)
        self.assertIsNone(cache.find(b, 0))
        self.assertEqual(len(self.loads), 1)

    def test_production_dsa_projection_reads_the_cpu_capture_without_cuda(self):
        selection = self.selection("dsa_decode_fwd")
        row = selection.by_uuid["a"]
        cache = compact.CompactInputCache(self.directory / "cache", selection, self.directory,
                                          phase="search", scratch_root=self.directory / "scratch", max_bytes=2000)
        fixture = SimpleNamespace(shape=(1, 2), dtype="int32", contents=selection.assets["a.capture"].read_bytes())
        tensor_source = Mock()
        tensor_source.get_tensor.return_value = fixture
        load = Mock(side_effect=lambda *_args, **_kwargs: nullcontext(tensor_source))
        with patch.dict(sys.modules, {"torch": SimpleNamespace(int32="int32"),
                                      "safetensors": SimpleNamespace(safe_open=load)}):
            self.assertEqual(cache._captured_inputs(row, 0), {"indices": fixture, "scale": 2})
            tensor_source.get_tensor.assert_called_once_with("indices")
            load.assert_called_once_with(selection.assets["a.capture"], framework="pt", device="cpu")
            fixture.shape = (1, 3)
            with self.assertRaisesRegex(ValueError, "Input does not match pinned shape/dtype"):
                cache._captured_inputs(row, 0)

    def test_moe_overflow_reuses_persistent_oracle_but_rebuilds_private_input(self):
        selection = self.selection("moe_fp8_fwd")
        cache = self.cache(selection, max_bytes=330)
        a, b, _ = selection.by_uuid.values()
        retained = cache.build(a, 0, with_oracle=True)
        with patch.object(base.os, "fsync", side_effect=AssertionError("scratch must not fsync")):
            unwritten_oracle = cache.build(b, 0)
        overflow = cache.build(b, 0, with_oracle=True)
        self.assertFalse(retained.scratch)
        self.assertTrue(overflow.scratch)
        self.assertEqual(unwritten_oracle.input_paths, overflow.input_paths)
        self.assertEqual(len(retained.input_paths), 1)
        self.assertEqual(len(overflow.input_paths), 1)
        self.assertLessEqual(cache._resident_bytes(), 330)
        self.assertEqual(self.oracle.expected.call_count, 2)
        cache.clear_workload(b["uuid"])
        self.assertFalse(overflow.input_paths[0].exists())
        self.assertTrue(overflow.expected_path.is_file())
        self.assertIsNone(cache.find(b, 0, with_oracle=True))
        replay = cache.build(b, 0, with_oracle=True)
        self.assertNotEqual(replay.input_paths, overflow.input_paths)
        self.assertEqual(replay.expected_path, overflow.expected_path)
        self.assertEqual(self.oracle.expected.call_count, 2)
        self.assertEqual(cache.find(a, 0, with_oracle=True), retained)
        final = self.cache(selection, phase="final", max_bytes=330)
        self.assertTrue(final.build(a, 101).scratch)
        with self.assertRaisesRegex(ValueError, "different byte limit"):
            self.cache(selection, max_bytes=1000)

    def test_dsa_pack_overflow_never_admits_dependent_case(self):
        selection = self.selection("dsa_decode_fwd")
        cache = self.cache(selection, max_bytes=50)
        a, _, _ = selection.by_uuid.values()
        overflow = cache.build(a, 0, with_oracle=True)
        self.assertTrue(overflow.scratch)
        self.assertEqual(len(overflow.input_paths), 2)
        self.assertEqual(cache._resident_bytes(), 0)
        cache.close()
        self.assertTrue(overflow.expected_path.is_file())
        self.assertFalse(any(path.exists() for path in overflow.input_paths))

    def test_two_publishers_cannot_overallocate_resident_inputs(self):
        selection = self.selection("moe_fp8_fwd")
        a, b, _ = selection.by_uuid.values()
        first = self.cache(selection, max_bytes=330)
        second = self.cache(selection, max_bytes=330)
        barrier = Barrier(2)

        def stage(path, tensors):
            barrier.wait(timeout=5)
            return self.stage_file(path, tensors)

        self.stage.side_effect = stage
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = tuple(pool.map(lambda pair: pair[0].build(pair[1], 0), ((first, a), (second, b))))
        self.assertEqual([case.scratch for case in results].count(True), 1)
        self.assertLessEqual(first._resident_bytes(), 330)


if __name__ == "__main__":
    unittest.main()
