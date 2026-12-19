"""Trusted, immutable staging for the exact JustGoal inputs and oracle outputs."""

from dataclasses import dataclass
import errno
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import stat
import sys
from tempfile import TemporaryDirectory

from justgoal_workloads import _sha256
from justgoal_worker import _input_parts, _stage_file


@dataclass(frozen=True)
class Case:
    input_path: Path
    snapshots: dict
    scalars: dict
    expected_path: Path | None = None


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _runtime_identity():
    # No CUDA query here. The caller may open a warm cache before GPU permission.
    env = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG",
           "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE")
    wsl_driver = Path("/usr/lib/wsl/lib/libcuda.so.1")
    return {
        "host": platform.node(),
        "platform": [sys.platform, platform.machine(), platform.release()],
        "python": [sys.executable, platform.python_version()],
        "packages": {name: _package_version(name) for name in ("torch", "safetensors", "triton")},
        "environment": {name: os.environ.get(name) for name in env},
        "wsl_cuda_driver": _file_stamp(wsl_driver.resolve()) if wsl_driver.is_file() else None,
    }


def _file_stamp(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
        raise ValueError(f"Not a nonempty regular file: {path}")
    return [info.st_size, info.st_mtime_ns]


def _check_directory(path):
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f"Not a regular cache directory: {path}")


def _mkdir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _check_directory(path)


def _sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _publish(destination, artifact_name, write):
    """Stage the artifact and receipt together, then make both visible atomically."""
    _mkdir(destination.parent)
    with TemporaryDirectory(prefix=".pending-", dir=destination.parent) as directory:
        draft = Path(directory)
        artifact = draft / artifact_name
        receipt = write(artifact)
        receipt["stamp"] = _file_stamp(artifact)
        metadata = draft / "receipt.json"
        metadata.write_text(_json(receipt) + "\n", encoding="utf-8")
        for path in (artifact, metadata):
            with path.open("r+b") as stream:
                path.chmod(stat.S_IRUSR)
                os.fsync(stream.fileno())
        _sync_directory(draft)
        try:
            draft.rename(destination)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            _check_directory(destination)
            return False
        _sync_directory(destination.parent)
        return True


def _read_published(directory, artifact_name, key):
    try:
        _check_directory(directory)
    except FileNotFoundError:
        return None
    artifact = directory / artifact_name
    metadata = directory / "receipt.json"
    try:
        _file_stamp(metadata)
        receipt = json.loads(metadata.read_text(encoding="utf-8"))
        if receipt.get("key") != key or receipt.get("stamp") != _file_stamp(artifact):
            raise ValueError("receipt and artifact differ")
    except (OSError, AttributeError, ValueError) as error:
        raise ValueError(f"Invalid published input cache entry: {directory}") from error
    return artifact, receipt


def _read_staged(path, names, scalars):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as staged:
        return {name: scalars[name] if name in scalars else staged.get_tensor(name) for name in names}


def _save_expected(path, expected):
    import torch

    torch.save(expected, path)


def load_expected(case):
    """Read the trusted oracle artifact on CPU, with tensor-only deserialization."""
    if case.expected_path is None:
        raise ValueError("Cached case has no oracle output")
    import torch

    return torch.load(case.expected_path, map_location="cpu", weights_only=True, mmap=True)


class InputCache:
    """Reuse evaluator-produced cases across candidates sharing a trusted cache root.

    The root is unavailable to candidate workers. Only the selected Case.input_path
    may be mounted read-only. Warm hits read receipts and stat files, without scanning
    tensor bytes. A published inconsistency is an error and is never overwritten.
    """

    def __init__(self, root, selection, qualification_root, *, phase, load_inputs_fn=None,
                 oracle=None, identity=None):
        if phase not in ("search", "final"):
            raise ValueError("Input-cache phase must be search or final")
        self.selection = selection
        self.qualification_root = Path(qualification_root)
        self._rows = selection.by_uuid
        self._load_inputs = load_inputs_fn
        self._oracle = oracle
        self._reference = None
        source_root = Path(__file__).resolve().parent
        sources = (Path(__file__), source_root / "justgoal_evaluator.py", source_root / "justgoal_worker.py",
                   source_root / "justgoal_workloads.py")
        reference_source = (_sha256(self.qualification_root / "moe.py")
                            if selection.reference_mode == "per_expert_fp32" else None)
        self.identity = _digest({
            "phase": phase,
            "task": selection.task_id,
            "provenance": selection.provenance,
            "definition": selection.definition,
            "reference_mode": selection.reference_mode,
            "reference_source": reference_source,
            "sources": {source.name: _sha256(source) for source in sources},
            "runtime": _runtime_identity(),
            "deployment": identity,
        })
        self.root = Path(root).absolute() / phase / self.identity

    def _case_key(self, row, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("Input cache requires a nonnegative integer seed")
        if self._rows.get(row.get("uuid")) != row:
            raise ValueError("Input-cache workload does not match the frozen selection")
        # Both seeds replay identical captures for GDN and use oracle seed 0.
        # Do not alias a future GDN row with random-valued inputs.
        if (seed == 101 and self.selection.task_id == "gdn_fwd"
                and all(item["type"] in ("safetensors", "scalar") for item in row["inputs"].values())):
            seed = 0
        return _digest({"identity": self.identity, "row": row, "seed": seed}), seed

    def _find(self, key, *, with_oracle):
        directory = self.root / key
        source = _read_published(directory / "input", "inputs.safetensors", key)
        if source is None:
            return None
        input_path, receipt = source
        snapshots, scalars = receipt.get("snapshots"), receipt.get("scalars")
        if not isinstance(snapshots, dict) or not isinstance(scalars, dict):
            raise ValueError(f"Invalid published input metadata: {input_path}")
        expected_path = None
        if with_oracle:
            expected = _read_published(directory / "oracle", "expected.pt", key)
            if expected is None:
                return None
            expected_path, oracle_receipt = expected
            if oracle_receipt.get("input_sha256") != _digest([snapshots, scalars]):
                raise ValueError(f"Cached oracle does not match its staged inputs: {expected_path}")
        return Case(input_path, snapshots, scalars, expected_path)

    def find(self, row, seed, *, with_oracle=False):
        """Return a published case without accessing the GPU or hashing large files."""
        key, _ = self._case_key(row, seed)
        return self._find(key, with_oracle=with_oracle)

    def _verified_assets(self, row):
        keys = {item["path"].removeprefix("./") for item in row["inputs"].values()
                if item["type"] == "safetensors"}
        for key in sorted(keys):
            path = self.selection.assets[key]
            expected = self.selection.provenance["captured_tensors"][key]
            stamp = _file_stamp(path)
            if stamp[0] != expected["size"] or _sha256(path) != expected["sha256"] or _file_stamp(path) != stamp:
                raise ValueError(f"Captured JustGoal tensor file changed: {path}")
            yield path, stamp

    def _make_inputs(self, row, seed):
        assets = tuple(self._verified_assets(row))
        load = self._load_inputs
        if load is None:
            from justgoal_evaluator import load_inputs as load
        inputs = load(self.selection, row, seed)
        for path, stamp in assets:
            if _file_stamp(path) != stamp:
                raise ValueError(f"Captured JustGoal tensor file changed: {path}")
        return inputs

    def _write_expected(self, path, row, seed, inputs):
        oracle = self._oracle
        if oracle is not None:
            _save_expected(path, oracle.expected(row["uuid"], seed, inputs))
            return
        from justgoal_evaluator import Oracle, reference_for

        if self._reference is None:
            self._reference = reference_for(self.selection, self.qualification_root)
        # Reuse the original writer and its exact tensor serialization.
        with TemporaryDirectory(dir=path.parent) as scratch:
            oracle = Oracle(self.selection, self._reference, Path(scratch), self.qualification_root)
            oracle.expected(row["uuid"], seed, inputs)
            (oracle.root / f"{row['uuid']}-{seed}.pt").replace(path)

    def build(self, row, seed, *, with_oracle=False):
        """Build a missing case with the original evaluator under the caller's GPU lock."""
        key, seed = self._case_key(row, seed)
        case = self._find(key, with_oracle=with_oracle)
        if case is not None:
            return case
        case = self._find(key, with_oracle=False)
        inputs = None
        if case is None:
            inputs = self._make_inputs(row, seed)
            tensors, scalars = _input_parts(inputs)

            def stage(path):
                return {"key": key, "snapshots": _stage_file(path, tensors), "scalars": scalars}

            if not _publish(self.root / key / "input", "inputs.safetensors", stage):
                inputs = None  # Another writer committed the source we must use.
            case = self._find(key, with_oracle=False)
        if not with_oracle:
            return case
        if inputs is None:
            inputs = _read_staged(case.input_path, self.selection.definition["inputs"], case.scalars)
        oracle_seed = 0 if self.selection.task_id == "gdn_fwd" and seed == 101 else seed

        def stage_oracle(path):
            self._write_expected(path, row, oracle_seed, inputs)
            return {"key": key, "input_sha256": _digest([case.snapshots, case.scalars])}

        _publish(self.root / key / "oracle", "expected.pt", stage_oracle)
        return self._find(key, with_oracle=True)

    load_expected = staticmethod(load_expected)
