"""Warm the existing JustGoal caches without constructing nonresident inputs."""

import argparse
from functools import partial
from itertools import chain
import json
import math
from pathlib import Path
import sys
import time

from justgoal_compact_cache import CompactInputCache, _INPUT
from justgoal_evaluator import DEPENDENCIES, QUALIFICATION_ROOT, TASK_IDS, load_selection, torch
from justgoal_evaluator_cached import PlannedInputs, _device_identity
from justgoal_evaluator_prepared import _assigned_cases
from justgoal_evaluator_strict import StrictInputs, _disable_tf32, _reap_scratch, _scratch_directory
from justgoal_input_cache import InputCache, _read_published
from justgoal_worker import _DTYPES


def _staged_size(definition, row, names):
    """Compute the byte size that the pinned worker's _stage_file will write."""
    axes = {name: spec["value"] for name, spec in definition["axes"].items() if spec["type"] == "const"}
    axes.update(row["axes"])
    header = {}
    end = 0
    for name in names:
        spec = definition["inputs"][name]
        dims = [axes[axis] if isinstance(axis, str) else axis for axis in spec["shape"]]
        dtype = spec["dtype"]
        element_size = torch.empty((0,), dtype=getattr(torch, dtype), device="cpu").element_size()
        size = math.prod(dims) * element_size
        header[name] = {"dtype": _DTYPES[dtype], "shape": dims, "data_offsets": [end, end + size]}
        end += size
    encoded_size = len(json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode())
    return 8 + encoded_size + (-encoded_size % 8) + end


def _additional_input_bytes(cache, row, seed):
    # A published input with a missing oracle does not use extra input quota.
    if cache.find(row, seed, with_oracle=False) is not None:
        return 0
    definition = cache.selection.definition
    names = [name for name in definition["inputs"] if row["inputs"][name]["type"] != "scalar"]
    pack_key = cache._pack_key(row, seed)
    if pack_key is None:
        return _staged_size(definition, row, names)
    random_names = [name for name, item in row["inputs"].items() if item["type"] == "random"]
    case_size = _staged_size(definition, row, [name for name in names if name not in random_names])
    pack = _read_published(cache.root / "packs" / pack_key, _INPUT, pack_key)
    return case_size if pack is not None else case_size + _staged_size(definition, row, random_names)


def _resident_misses(inputs, *, compact):
    available = None
    for key, entry in inputs.prepared.items():
        if entry is not None:
            continue
        # Recheck in case another evaluator published this entry after preflight.
        entry = inputs._find(key)
        if entry is not None:
            inputs.prepared[key] = entry
            continue
        if not compact:
            yield key
            continue
        uuid, seed = key
        size = _additional_input_bytes(inputs.cache, inputs.members[uuid], seed)
        if size:
            if available is None:
                available = inputs.cache.max_bytes - inputs.cache._resident_bytes()
            if size > available:
                continue
            available -= size
        yield key


def warm_resident(lock_path, inputs, *, scratch=None):
    compact = scratch is not None
    lock_acquired = next(_resident_misses(inputs, compact=compact), None) is not None
    queue_seconds = gpu_seconds = 0.0
    if lock_acquired:
        import fcntl

        # Recompute the plan while holding the original GPU lock. The cache
        # still applies its own quota and immutable publication checks on build.
        with lock_path.open("rb") as lock:
            queued = time.monotonic()
            fcntl.flock(lock, fcntl.LOCK_EX)
            acquired = time.monotonic()
            queue_seconds = acquired - queued
            pending = _resident_misses(inputs, compact=compact)
            first = next(pending, None)
            if first is not None:
                if scratch is not None:
                    _reap_scratch(scratch)
                _disable_tf32()
                for key in chain((first,), pending):
                    entry = inputs.get(*key)
                    if compact and entry.scratch:
                        raise RuntimeError(f"Resident warm-up exceeded the input quota for {key}")
            gpu_seconds = time.monotonic() - acquired
    for key, entry in inputs.prepared.items():
        if entry is not None:
            inputs.get(*key)
    return {
        "cache": {**inputs.counts, "overflow_skipped": sum(entry is None for entry in inputs.prepared.values())},
        "cache_identity": inputs.cache.identity,
        "gpu_lock_acquired": lock_acquired,
        "gpu_queue_seconds": queue_seconds,
        "gpu_seconds": gpu_seconds,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_IDS, required=True)
    parser.add_argument("--mode", choices=("warm-cache",), required=True)
    parser.add_argument("--resident-only", action="store_true", required=True)
    parser.add_argument("--shapes")
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--reference-file", type=Path, required=True)
    parser.add_argument("--qualification-root", type=Path, default=QUALIFICATION_ROOT)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--cache-phase", choices=("search", "final"), required=True)
    parser.add_argument("--max-cache-gib", type=int)
    parser.add_argument("--global-gpu-lock", type=Path, required=True)
    parser.add_argument("--full-diagnostics", action="store_true", help="Accepted from the GDN route")
    args = parser.parse_args(argv)
    args.workload = None
    compact = args.task != "gdn_fwd"
    if not args.cache_root.is_absolute() or (compact and (args.max_cache_gib or 0) < 1):
        parser.error("Provide an absolute trusted cache root and a positive input budget for DSA or MoE")
    if (not args.global_gpu_lock.is_absolute()
            or args.global_gpu_lock.resolve() != (DEPENDENCIES.parent / "gpu.lock").resolve()):
        parser.error("Warm-up requires the existing shared JustGoal GPU lock")

    sys.path.insert(0, str(DEPENDENCIES))
    selection = load_selection(args.task, qualification_root=args.qualification_root, verify_assets=False)
    if args.shapes is None:
        args.shapes = ",".join(selection.shape_ids)
    cases, seeds = _assigned_cases(parser, args, selection)
    members = selection.by_uuid
    frozen = json.loads(args.reference_file.read_text(encoding="utf-8"))[args.task]
    if set(frozen) != set(members) or any(type(t) not in (int, float)
                                         or not math.isfinite(t) or t <= 0 for t in frozen.values()):
        parser.error("Frozen reference must contain exactly one positive latency per workload")
    identity = {"gpu": _device_identity()}

    if compact:
        args.cache_root.mkdir(parents=True, exist_ok=True)
        with _scratch_directory(args.cache_root) as scratch:
            create_cache = partial(
                CompactInputCache, args.cache_root, selection, args.qualification_root, scratch_root=scratch,
                max_bytes=args.max_cache_gib * 2**30, identity=identity,
            )
            cache = create_cache(phase=args.cache_phase)
            public = create_cache(phase="search") if args.cache_phase == "final" else None
            inputs = StrictInputs(cache, cases, seeds, args.mode, members, public_timing_cache=public)
            try:
                summary = warm_resident(args.global_gpu_lock, inputs, scratch=scratch)
            finally:
                cache.close()
    else:
        cache = InputCache(args.cache_root, selection, args.qualification_root,
                           phase=args.cache_phase, identity=identity)
        inputs = PlannedInputs(cache, cases, seeds, args.mode, members)
        summary = warm_resident(args.global_gpu_lock, inputs)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
