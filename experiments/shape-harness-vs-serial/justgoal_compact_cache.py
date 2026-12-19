"""Share DSA random inputs and bound resident MoE input staging on disk."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from justgoal_input_cache import (
    InputCache, _digest, _file_stamp, _mkdir, _publish, _read_published, _read_staged, _sha256,
)
from justgoal_worker import _input_parts, _stage_file


_INPUT = "inputs.safetensors"


def _publish_scratch(destination, source, receipt):
    """Publish a temporary case atomically, without flushing data discarded after use."""
    with TemporaryDirectory(prefix=".scratch-", dir=destination.parent) as directory:
        pending = Path(directory)
        artifact = pending / _INPUT
        source.replace(artifact)
        artifact.chmod(0o400)
        data = {**receipt, "stamp": _file_stamp(artifact)}
        (pending / "receipt.json").write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
        pending.rename(destination)


@dataclass(frozen=True)
class CompactCase:
    input_paths: tuple[Path, ...]
    snapshots: dict
    scalars: dict
    expected_path: Path | None
    scratch: bool
    input_names: tuple[tuple[str, ...], ...]


@contextmanager
def _admission_lock(path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class CompactInputCache(InputCache):
    """Bound resident input bytes across the two phases of this task's cache root.

    Admission never evicts published inputs. Receipts and the small expected-output
    artifacts are independent of the input quota. Overflow lives only in a private
    per-workload scratch directory on the same filesystem as the resident store.
    Calls that build inputs or missing oracles require the existing GPU lock.
    """

    def __init__(self, root, selection, qualification_root, *, phase, scratch_root, max_bytes, identity=None,
                 load_inputs_fn=None, oracle=None):
        if selection.task_id not in ("dsa_decode_fwd", "moe_fp8_fwd"):
            raise ValueError("Compact input cache requires DSA or MoE")
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Compact input cache needs a nonnegative byte limit")
        self.budget_root = Path(root).absolute() / "compact" / selection.task_id
        self.scratch_root = Path(scratch_root).absolute()
        self.max_bytes = max_bytes
        self._scratch = {}
        super().__init__(self.budget_root, selection, qualification_root, phase=phase, oracle=oracle,
                         load_inputs_fn=load_inputs_fn,
                         identity={"runtime": identity, "compact": _sha256(Path(__file__))})
        self._check_limit()

    def _check_limit(self):
        path = self.budget_root / "max-input-bytes"
        if path.exists() and int(path.read_text(encoding="ascii")) != self.max_bytes:
            raise ValueError(f"Compact input cache already uses a different byte limit: {path}")

    def _budget(self):
        lock = self.budget_root / ".admission.lock"
        _mkdir(self.budget_root)
        return _admission_lock(lock)

    def _freeze_limit(self):
        limit = self.budget_root / "max-input-bytes"
        if not limit.exists():
            with TemporaryDirectory(prefix=".limit-", dir=self.budget_root) as directory:
                pending = Path(directory) / limit.name
                pending.write_text(str(self.max_bytes) + "\n", encoding="ascii")
                pending.replace(limit)
        self._check_limit()

    def _resident_bytes(self):
        patterns = ("packs/*/inputs.safetensors", "cases/*/input/inputs.safetensors")
        return sum(_file_stamp(path)[0] for phase in ("search", "final") for pattern in patterns
                   for path in (self.budget_root / phase).glob("*/" + pattern))

    def _private_dir(self, uuid):
        if uuid not in self._scratch:
            _mkdir(self.scratch_root)
            self._scratch[uuid] = TemporaryDirectory(prefix="case-", dir=self.scratch_root)
        return Path(self._scratch[uuid].name)

    def clear_workload(self, uuid):
        directory = self._scratch.get(uuid)
        if directory is not None:
            directory.cleanup()
            del self._scratch[uuid]

    def close(self):
        for uuid in tuple(self._scratch):
            self.clear_workload(uuid)

    def _pack_key(self, row, seed):
        if self.selection.task_id != "dsa_decode_fwd":
            return None
        # The pinned loader resets CUDA RNG per row. Its generator consumption
        # depends on the ordered random recipes and full axes, never on loaded
        # sparse indices or scalar values. Keep full axes even if two draws happen
        # to coincide across shapes in the current runtime.
        recipes = [(name, row["inputs"][name]) for name in self.selection.definition["inputs"]
                   if row["inputs"][name]["type"] == "random"]
        if not recipes:
            return None
        return _digest({"identity": self.identity, "axes": row["axes"], "seed": seed, "ordered": recipes})

    def _case_dir(self, key):
        return self.root / "cases" / key

    def _find_input(self, uuid, key):
        directory = self._case_dir(key) / "input"
        source = _read_published(directory, _INPUT, key)
        if source is not None:
            return source, False
        if uuid in self._scratch:
            local = Path(self._scratch[uuid].name) / key / "input"
            source = _read_published(local, _INPUT, key)
            if source is not None:
                return source, True
        return None, False

    def _find_case(self, row, key, *, with_oracle):
        source, scratch = self._find_input(row["uuid"], key)
        if source is None:
            return None
        input_path, receipt = source
        snapshots = receipt["snapshots"]
        scalars = receipt["scalars"]
        expected = None
        paths = (input_path,)
        names = (tuple(snapshots),)
        pack_key = receipt.get("pack_key")
        if pack_key is not None:
            pack_dir = (input_path.parent.parent / "pack" if receipt["scratch_pack"]
                        else self.root / "packs" / pack_key)
            pack = _read_published(pack_dir, _INPUT, pack_key)
            if pack is None:
                raise ValueError(f"Compact DSA input lost its random pack: {input_path}")
            pack_path, pack_receipt = pack
            random_snapshots = pack_receipt["snapshots"]
            if (receipt["pack_sha256"] != _digest(random_snapshots)
                    or set(random_snapshots) & set(snapshots)):
                raise ValueError(f"Compact DSA input has the wrong random pack: {input_path}")
            paths = (pack_path, input_path)
            names = (tuple(random_snapshots), tuple(snapshots))
            snapshots = {**random_snapshots, **snapshots}
        if with_oracle:
            oracle = _read_published(self._case_dir(key) / "oracle", "expected.pt", key)
            if oracle is None:
                return None
            expected, oracle_receipt = oracle
            if oracle_receipt["input_sha256"] != _digest([snapshots, scalars]):
                raise ValueError(f"Compact oracle does not match the input: {expected}")
        return CompactCase(paths, snapshots, scalars, expected, scratch, names)

    def find(self, row, seed, *, with_oracle=False):
        key, _ = self._case_key(row, seed)
        return self._find_case(row, key, with_oracle=with_oracle)

    def _captured_inputs(self, row, seed):
        assets = tuple(self._verified_assets(row))
        definition = dict(self.selection.definition)
        definition["inputs"] = {name: spec for name, spec in definition["inputs"].items()
                                if row["inputs"][name]["type"] != "random"}
        if self._load_inputs is not None:
            selection = SimpleNamespace(task_id=self.selection.task_id, definition=definition, assets=self.selection.assets)
            inputs = self._load_inputs(selection, row, seed)
        else:
            import torch
            from safetensors import safe_open

            axes = {name: spec["value"] for name, spec in definition["axes"].items() if spec["type"] == "const"}
            axes.update(row["axes"])
            inputs = {}
            for name, spec in definition["inputs"].items():
                item = row["inputs"][name]
                if item["type"] == "scalar":
                    inputs[name] = item["value"]
                    continue
                path = self.selection.assets[item["path"].removeprefix("./")]
                with safe_open(path, framework="pt", device="cpu") as source:
                    tensor = source.get_tensor(item["tensor_key"])
                dims = tuple(axes[axis] if isinstance(axis, str) else axis for axis in spec["shape"])
                if tuple(tensor.shape) != dims or tensor.dtype != getattr(torch, spec["dtype"]):
                    raise ValueError(f"Input does not match pinned shape/dtype: {row['uuid']}/{name}")
                inputs[name] = tensor
        for path, stamp in assets:
            if _file_stamp(path) != stamp:
                raise ValueError(f"Captured JustGoal tensor file changed: {path}")
        return inputs

    def _stage(self, source_tensors, receipt, resident, scratch):
        # Write once on the staging filesystem. Publishing uses a same-device
        # hardlink whether the bytes become resident or remain in scratch.
        _mkdir(scratch.parent)
        with TemporaryDirectory(prefix=".stage-", dir=scratch.parent) as directory:
            draft = Path(directory) / _INPUT
            snapshots = _stage_file(draft, source_tensors)
            record = {**receipt, "snapshots": snapshots}

            def publish(path):
                if os.name == "nt":
                    # NTFS read-only hardlinks cannot be unlinked by TemporaryDirectory.
                    shutil.copyfile(draft, path)
                else:
                    os.link(draft, path)
                return dict(record)

            with self._budget():
                self._freeze_limit()
                existing = _read_published(resident, _INPUT, receipt["key"]) if resident is not None else None
                if existing is not None:
                    if any(existing[1].get(k) != v for k, v in record.items()):
                        raise ValueError(f"Published compact input differs from an identical request: {resident}")
                    return existing, True
                if resident is not None and self._resident_bytes() + _file_stamp(draft)[0] <= self.max_bytes:
                    _publish(resident, _INPUT, publish)
                    return _read_published(resident, _INPUT, receipt["key"]), True
            _publish_scratch(scratch, draft, record)
            return _read_published(scratch, _INPUT, receipt["key"]), False

    def _build_input(self, row, seed, key):
        uuid = row["uuid"]
        scratch = self._private_dir(uuid) / key
        pack_key = self._pack_key(row, seed)
        pack_dir = self.root / "packs" / pack_key if pack_key is not None else None
        pack = _read_published(pack_dir, _INPUT, pack_key) if pack_dir is not None else None
        full_inputs = None if pack is not None else self._make_inputs(row, seed)
        partial_inputs = self._captured_inputs(row, seed) if pack is not None else full_inputs
        tensors, scalars = _input_parts(partial_inputs)
        receipt = {"key": key, "scalars": scalars}
        if pack_key is not None:
            shared = True
            if pack is None:
                random_tensors = {name: tensors.pop(name) for name, item in row["inputs"].items()
                                  if item["type"] == "random"}
                pack, shared = self._stage(random_tensors, {"key": pack_key}, pack_dir, scratch / "pack")
            receipt.update(pack_key=pack_key, pack_sha256=_digest(pack[1]["snapshots"]), scratch_pack=not shared)
        resident = None if receipt.get("scratch_pack") else self._case_dir(key) / "input"
        self._stage(tensors, receipt, resident, scratch / "input")
        return full_inputs

    def _read_inputs(self, case):
        inputs = dict(case.scalars)
        for path, names in zip(case.input_paths, case.input_names):
            inputs.update(_read_staged(path, names, {}))
        return {name: inputs[name] for name in self.selection.definition["inputs"]}

    def build(self, row, seed, *, with_oracle=False):
        key, seed = self._case_key(row, seed)
        case = self._find_case(row, key, with_oracle=with_oracle)
        if case is not None:
            return case
        staged = self._find_case(row, key, with_oracle=False)
        full_inputs = None
        if staged is None:
            full_inputs = self._build_input(row, seed, key)
            staged = self._find_case(row, key, with_oracle=False)
        if not with_oracle:
            return staged
        if self._find_case(row, key, with_oracle=True) is None:
            inputs = full_inputs if full_inputs is not None else self._read_inputs(staged)

            def stage_oracle(path):
                self._write_expected(path, row, seed, inputs)
                return {"key": key, "input_sha256": _digest([staged.snapshots, staged.scalars])}

            _publish(self._case_dir(key) / "oracle", "expected.pt", stage_oracle)
        return self._find_case(row, key, with_oracle=True)
