"""Synthetic smoke example. All timings are invented, not GPU measurements."""
import argparse
import hashlib
import json
from .core import Search, replay


def trace():
    shapes = ["small", "large"]
    rows = [("root", None, [100, 100]),
            ("small_v1", "root", [70, 150]),
            ("small_v2", "root", [65, 160]),
            ("large_v1", "root", [150, 70]),
            ("composed", "root", [74, 75])]
    return {"synthetic": True,
            "config": {"shapes": shapes, "reference_us": [100, 100], "min_support": 2},
            "evaluations": [{"id": name, "parent_id": parent,
                             "source_sha256": hashlib.sha256(json.dumps([name, values]).encode()).hexdigest(),
                             "result": {"mode": "evaluate", "all_pass": True,
                                        "shapes": {s: {"all_pass": True, "candidate": {"median_us": t}}
                                                   for s, t in zip(shapes, values)}}}
                            for name, parent, values in rows]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit-trace", action="store_true")
    parser.add_argument("--policy", choices=Search.POLICIES, default="conflict")
    args = parser.parse_args()
    data = trace()
    output = data if args.emit_trace else {"synthetic": True, **replay(data, args.policy)}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
