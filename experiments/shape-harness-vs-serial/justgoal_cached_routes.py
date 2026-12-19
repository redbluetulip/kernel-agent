"""Trusted routes to the protocol-preserving cached evaluators."""

from pathlib import PurePosixPath


CACHE_HOME = PurePosixPath("/path/to/runtime/cache")

_TASKS = {
    "gdn_fwd": ("justgoal_evaluator_cached.py", "gdn-inputs-v1", ("--full-diagnostics",)),
    "dsa_decode_fwd": ("justgoal_evaluator_strict.py", "justgoal-strict-v1", ("--max-cache-gib", "21")),
    "moe_fp8_fwd": ("justgoal_evaluator_strict.py", "justgoal-strict-v1", ("--max-cache-gib", "14")),
}


def strict_evaluator_args(task, phase):
    """Return the pinned evaluator filename and cache flags for one task."""
    if phase not in {"search", "final", "{phase}"}:
        raise ValueError("Cached evaluator phase must be search or final")
    try:
        filename, directory, options = _TASKS[task]
    except KeyError as error:
        raise ValueError(f"No strict cached evaluator for {task!r}") from error
    return filename, ("--cache-root", str(CACHE_HOME / directory), "--cache-phase", phase, *options)


def strict_runtime_files():
    """Files to pin for all three routes, including their trusted worker modules."""
    return (
        "candidate_worker.py",
        "isolated_evaluator.py",
        "justgoal_cached_routes.py",
        "justgoal_compact_cache.py",
        "justgoal_evaluator.py",
        "justgoal_evaluator_cached.py",
        "justgoal_evaluator_prepared.py",
        "justgoal_evaluator_strict.py",
        "justgoal_input_cache.py",
        "justgoal_worker.py",
        "justgoal_worker_cached.py",
        "justgoal_worker_compact.py",
        "justgoal_worker_prepared.py",
        "justgoal_workloads.py",
    )
