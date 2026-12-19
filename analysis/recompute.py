"""Recompute the reported window and GDN comparisons from the exported tables."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as gm, median

from windows import window_metrics

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent / "experiments"
GUIDANCE = EXPERIMENTS / "gdn-0019-guidance"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def concentration():
    groups = defaultdict(list)
    for row in read(HERE / "candidate_routes.csv"):
        for key in ("submission", "prior_started_request", "prior_scored_request"):
            row[key] = int(row[key]) if row[key] else None
        for key in ("new_scored_source", "evaluation_started", "documented_revisit"):
            row[key] = row[key] == "True"
        row["search_score"] = float(row["search_score"]) if row["search_score"] else None
        groups[row["run"]].append(row)
    print("Runs / full submissions:", len(groups), sum(map(len, groups.values())))
    paired = []
    for row in read(HERE / "windows.csv"):
        if not row["baseline"]:
            continue
        records = groups[row["run"]]
        anchor = records[int(row["baseline"]) - 1]
        result = window_metrics(records, anchor, row["scheme"])
        assert result["paired"] == (row["paired"] == "True")
        for key in ("early_fine_share", "late_fine_share"):
            if row[key]:
                assert math.isclose(result[key], float(row[key]))
        if row["scheme"] == "primary" and result["paired"]:
            paired.append((result["early_fine_share"], result["late_fine_share"]))
    print("Increased concentration:", sum(b > a for a, b in paired), "/", len(paired))
    print("Median early / late:", *(f"{median(v):.1%}" for v in zip(*paired)))


def guidance():
    points = {int(r["submission"]): r for r in read(GUIDANCE / "goal_search.csv")}
    score = lambda i: float(points[i]["speedup_vs_FLA"])
    print(f"Goal 0019 to 0043: {score(43) / score(19) - 1:+.4%}")
    expert = {(r["shape"], r["workload_uuid"]): float(r["public_median_us"])
              for r in read(HERE / "baselines.csv") if r["task"] == "gdn_fwd"}
    assert len(expert) == 100
    labels = {"Goal GDN A": "A", "Goal GDN B": "B", "GDN 0019": "0019", "GDN 0043": "0043"}
    groups = defaultdict(lambda: defaultdict(list))
    seen = defaultdict(set)
    for r in read(EXPERIMENTS / "expert-baseline-comparison/seven-final/workloads.csv"):
        if r["group"] not in labels:
            continue
        key = labels[r["group"]], int(r["repetition"])
        pair = r["shape"], r["workload"]
        assert pair not in seen[key]
        seen[key].add(pair)
        assert math.isclose(expert[pair], float(r["expert_us"]))
        groups[key][r["shape"]].append(expert[pair] / float(r["candidate_us"]))
    expected = {(r["arm"], int(r["block"])): float(r["speedup_vs_FLA"])
                for r in read(GUIDANCE / "prompt_validation.csv")}
    assert len(expected) == 12 and groups.keys() == expected.keys()
    scores = {}
    for key, shapes in groups.items():
        assert seen[key] == expert.keys() and len(shapes) == 77
        scores[key] = gm(gm(v) for v in shapes.values())
        assert math.isclose(scores[key], expected[key], rel_tol=1e-9)
    for arm in labels.values():
        print(f"{arm} vs FLA: {gm(scores[arm, i] for i in (1, 2, 3)):.6f}x")
    ratios = [scores["A", i] / scores["B", i] for i in (1, 2, 3)]
    print(f"Paired A/B: {gm(ratios):.6f}x (one search per arm)")


if __name__ == "__main__":
    concentration()
    guidance()
