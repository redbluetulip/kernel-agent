"""Plan a single-seed archived MoE check. Explicit --execute requires authorization."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

from prepare import HERE, LIVE, MOE, OLD, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("original", "corrected"), required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
        parser.error("Run inside HISTORICAL_WSL")
    sys.path.insert(0, str(OLD / "atrex"))
    from evaluator import EvaluationStopped, SMOKE_CASES, configure_release, plan, run_evaluation

    configure_release(HERE / "release.json")
    replay = read(HERE / "kda-moe-offline-replay.json")
    source = Path(replay["source"]).read_bytes()
    if hashlib.sha256(source).hexdigest() != replay["sha256"]:
        raise ValueError("Archived C01 source changed")
    if args.variant == "corrected":
        from replay_moe_compile import repaired_source
        source = repaired_source(source.decode("utf-8")).encode("utf-8")
    target = Path(LIVE / "short-checks" / f"kda-moe-c01-{args.variant}")
    entry = target / "source/candidate.py"
    output = target / "result.json"
    shape, workload = SMOKE_CASES[MOE]
    options = {"mode": "check", "phase": "search", "shape": shape, "workload": workload}
    invocation, _ = plan(MOE, entry, output, **options)
    invocation.update(execute=args.execute, source_sha256=hashlib.sha256(source).hexdigest(),
                      active_budget_seconds=180, queue_budget_seconds=60)
    print(json.dumps(invocation, indent=2), flush=True)
    if not args.execute:
        return 0
    entry.parent.mkdir(parents=True, exist_ok=False)
    entry.write_bytes(source)
    stopped = False
    entered = None

    def signal_stop(*_):
        nonlocal stopped
        stopped = True

    def queue_state(waiting, at):
        nonlocal entered
        entered = at if waiting else None

    def cancelled():
        return stopped or (entered is not None and time.monotonic() - entered >= 60)

    signal.signal(signal.SIGTERM, signal_stop)
    signal.signal(signal.SIGINT, signal_stop)
    try:
        result = run_evaluation(MOE, entry, output, **options, timeout=180,
                                queue_state=queue_state, cancelled=cancelled)
    except EvaluationStopped:
        return 130
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
