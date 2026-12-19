"""Trusted CPU evaluator fixture. Source markers model timing, not GPU behavior."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mode", "shapes", "seeds", "phase", "workload", "ncu", "ncu-launch-cap"):
        parser.add_argument("--" + key)
    for key in ("candidate", "output", "ncu-report"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    # The fixture compiles Python and checks known markers. It never imports candidate code.
    source = args.candidate.read_text(encoding="utf-8")
    compile(source, str(args.candidate), "exec")
    task = json.loads((args.output.parents[2] / "configuration.json").read_text(encoding="utf-8"))["task"]
    if "# runtime-error" in source:
        raise RuntimeError("Fixture simulates a candidate launch failure")
    latency = 25.0 if "# slow" in source else 10.0
    seeds = list(map(int, args.seeds.split(",")))
    rows = {}
    for shape in args.shapes.split(","):
        cases = [args.workload] if args.workload else task["workload_ids"][shape]
        correct = ("# fast" in source or "# slow" in source) and not (
            "# fail-final" in source and args.phase == "final"
        )
        checks = [{"seed": seed, "all_pass": correct, "inputs_unchanged": correct,
                   "outputs": [{"pass": correct, "max_abs_error": 0.0 if correct else 0.25,
                                "atol": tolerance}
                               for tolerance in (0.01, 0.0002)]} for seed in seeds]
        measured = cases[:-1] if "# incomplete" in source else cases
        row = {"all_pass": correct, "checks": checks, "workloads": {
            case: {"status": "pass" if correct else "incorrect", "all_pass": correct, "checks": checks}
            for case in measured
        }}
        if args.mode == "evaluate" and correct:
            row["candidate"] = {"median_us": latency}
        rows[shape] = row
    out = {"mode": args.mode, "shapes": rows, "all_pass": all(item["all_pass"] for item in rows.values()),
           "evidence_kind": "cpu_fixture"}
    if "# policy-pass" in source:
        out["implementation_pass"] = True
    elif "# policy-fail" in source:
        out["implementation_pass"] = False
    if args.mode == "profile" and out["all_pass"]:
        args.ncu_report.write_text("CPU fixture profile report\n", encoding="utf-8")
        out["profile_workload_uuid"] = next(iter(next(iter(rows.values()))["workloads"]))
    args.output.write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
