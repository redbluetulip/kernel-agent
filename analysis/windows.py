"""Route analysis extracted from the Chapter 3 study. Inputs are ordered by submission."""
from collections import Counter
from datetime import datetime

MIN_WINDOW = 4


def mode(window, key):
    counts = Counter(r[key] for r in window)
    if not counts:
        return dict(n=0, modes="", mode_n=0, share=None, routes="", n_routes=0, hhi=None)
    max_count = max(counts.values())
    n = len(window)
    return dict(n=n, modes="; ".join(sorted(k for k, v in counts.items() if v == max_count)),
                mode_n=max_count, share=max_count / n,
                routes="; ".join(f"{key}={count}" for key, count in
                                 sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
                n_routes=len(counts), hhi=sum((count / n) ** 2 for count in counts.values()))


def gain(rows, opening):
    return 100 * (max([opening, *(r["search_score"] for r in rows)]) / opening - 1)


def timestamp(value):
    return datetime.fromisoformat(value) if value else None


def window_metrics(records, baseline, scheme):
    if baseline is None:
        return {}
    bn = baseline["submission"]
    closed = timestamp(baseline["finished_at"])
    prefix = [r for r in records if r["submission"] <= bn]
    suffix = [r for r in records if r["submission"] > bn and
              (not closed or not r["submitted_at"] or timestamp(r["submitted_at"]) >= closed)]
    early = [r for r in prefix if r["new_scored_source"]]
    late = [r for r in suffix if r["new_scored_source"]]
    if scheme == "matched":
        n = min(len(early), len(late))
        early = early[-n:] if n else []
        late = late[-n:] if n else []
        if early and late:
            prefix = [r for r in prefix if r["submission"] >= early[0]["submission"]]
            suffix = [r for r in suffix if r["submission"] >= late[0]["submission"]]

    early_scored = [r for r in prefix if r["search_score"] is not None]
    late_scored = [r for r in suffix if r["search_score"] is not None]
    opening = max(r["search_score"] for r in records[:bn] if r["search_score"] is not None)
    if scheme == "matched" and suffix:
        opening = max([opening, *(r["search_score"] for r in records
                                  if r["submission"] < suffix[0]["submission"] and
                                  r["search_score"] is not None)])
    result = dict(
        baseline=bn, baseline_score=baseline["search_score"], opening_incumbent=opening,
        early_window=f"{prefix[0]['submission']:04d}–{prefix[-1]['submission']:04d}" if prefix else "",
        late_window=f"{suffix[0]['submission']:04d}–{suffix[-1]['submission']:04d}" if suffix else "",
        early_scored_receipts=len(early_scored), late_scored_receipts=len(late_scored),
        paired=len(early) >= MIN_WINDOW and len(late) >= MIN_WINDOW,
        late_eligible=len(late) >= MIN_WINDOW,
        late_submitted=len(suffix), late_repeat_requests=sum(r["prior_started_request"] is not None
                                                             for r in suffix if r["evaluation_started"]),
        late_statuses="; ".join(f"{k}={v}" for k, v in sorted(Counter(
            r["evaluation_status"] for r in suffix).items())),
        late_new_gain_pct=gain(late, opening) if late_scored else None,
        late_receipt_gain_pct=gain(late_scored, opening) if late_scored else None,
        late_peak_submission=max(late_scored, key=lambda r: r["search_score"])["submission"] if late_scored else None,
        late_historical_control_ids="; ".join(f"{r['submission']:04d}" for r in late_scored if
                                              r["prior_scored_request"] is not None and r["prior_scored_request"] <= bn),
        late_documented_revisit_ids="; ".join(f"{r['submission']:04d}" for r in suffix if r["documented_revisit"]),
        early_new_gain_pct=gain(early, early_scored[0]["search_score"]) if early_scored else None,
        early_gain_from_first_score_pct=(gain(early_scored, early_scored[0]["search_score"])
                                         if early_scored else None),
    )
    for resolution, key in [("fine", "source_route"), ("coarse", "computation_route")]:
        late_stats = mode(late, key)
        early_stats = mode(early, key)
        for phase, stats in [("early", early_stats), ("late", late_stats)]:
            result.update({f"{phase}_{resolution}_{k}": v for k, v in stats.items()})
        modal = set(late_stats["modes"].split("; "))
        alternatives = [r for r in late if r[key] not in modal]
        historical = [r for r in late_scored if r[key] not in modal and r["prior_scored_request"] is not None]
        result[f"late_{resolution}_alternative_new_ids"] = "; ".join(f"{r['submission']:04d}" for r in alternatives)
        result[f"late_{resolution}_alternative_repeat_ids"] = "; ".join(f"{r['submission']:04d}" for r in historical)
        result[f"late_{resolution}_alternative_new_n"] = len(alternatives)
        result[f"late_{resolution}_unscored_alternative_paths"] = "; ".join(
            f"{r['submission']:04d} ({r['evaluation_status']})" for r in suffix
            if r["search_score"] is None and r[key] not in modal and r["evaluation_started"])
        result[f"{resolution}_share_change"] = (late_stats["share"] - early_stats["share"]
                                                if early and late else None)
    return result
