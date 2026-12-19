"""Write a window ledger for all formal runs and a feasible stratified audit sample."""

from collections import defaultdict
from pathlib import Path

from analyze import INDEX, OUT, read, dump, order_events, eligible, gain


def anchor(run, events):
    series = order_events(run, events)
    if not series:
        return None
    good = list(eligible(series, distinct=True))
    if not good:
        lo, hi, rule = max(1, len(series) - 2), len(series), "last observed correctness or execution outcomes"
    elif len(good) == 1:
        lo, hi, rule = max(1, good[0][0] - 1), good[0][0], "first passing scored endpoint"
    else:
        first, ref = good[0]
        gains = []
        for i, row in good[1:]:
            rel = gain(row["score"], ref["score"], row["score_kind"]) if row["score_kind"] == ref["score_kind"] else None
            if rel and rel > 0:
                gains.append((rel, i, first))
                ref, first = row, i
        if gains and (v := max(gains))[0] > 0.10:
            _, hi, oldbest = v
            lo, rule = max(oldbest, hi - 2), "largest relative record gain after first pass"
        else:
            hi = len(series)
            lo, rule = max(1, hi - 2), "last comparable search interval"
    return dict(selection_rule=rule, start_eval={
        key: series[lo - 1].get(key) for key in ("index_id", "event_id", "version", "evidence", "source_artifact")
    }, end_eval={
        key: series[hi - 1].get(key) for key in ("index_id", "event_id", "version", "evidence", "source_artifact")
    }, target_search_index=hi, total_search=len(series))


def assignment(rid):
    if rid.startswith("JG/"):
        if rid == "JG/astra--gdn_fwd-single-t8192_n20-rep3":
            return "exploration"
        return "justgoal"  # balanced across all model-task-scope combinations
    if rid.startswith("INFO/") and any(rid.endswith(x) for x in ("n20-r1-grouped_metrics", "n20-r1-raw_ncu", "n20-r1-feedback_only")):
        return "justgoal"
    if rid.startswith("A800/"):
        return "exploration" if "linear_sigmoid_mul" in rid else "atrex"
    if rid.startswith("A800-retry/") and any(rid.endswith("/" + x) for x in (
            "attention_forward", "causal_conv1d", "chunk_gated_delta_rule_state", "fused_qkv_rope")):
        return "atrex"
    if rid.startswith("AT/") and (rid.endswith("/rep2") or rid.endswith("/block_scaled_mm/rep1")):
        return "atrex"
    if rid.startswith("FUSED/"):
        return "atrex"
    if rid.startswith("KDA/"):
        return "exploration" if "dsa_decode_fwd" in rid else "december"
    if rid.startswith(("Atrex-Dec/", "E1/")):
        return "december"
    if rid.startswith("K-Search/") and "high-unset-max" in rid:
        return "december"
    if rid.startswith("SH/prepared-gdn-six-hour"):
        return "exploration" if rid.endswith("gdn_fwd-serial-r1") else "december"
    if rid.startswith("SH/prepared-justgoal-moe-restart"):
        return "december"
    if rid.startswith("A800-retry/"):
        return "remote_followup"
    if rid.startswith("AT/"):
        return "episode_followup"
    if rid.startswith(("INFO/", "SH/", "K-Search/")):
        return "mixed_followup"
    return "unassigned"


def main():
    index = read(INDEX / "runs.jsonl")
    byrun = defaultdict(list)
    for r in read(INDEX / "events.jsonl"):
        if r["kind"] == "measurement":
            byrun[r["run_id"]].append(r)
    out = []
    for i, r in enumerate((r for r in index if r["tier"] == "formal"), 1):
        rid = r["run_id"]
        a = anchor(rid, byrun[rid])
        row = dict(window_id=f"S{i:03d}", run_id=rid, assignment=assignment(rid), run_status=r.get("status"),
                   raw_run=r["source"], state="possible" if a else "no_indexed_search_window", **(a or {}))
        out.append(row)
    dump("window_ledger.jsonl", out)
    for name in ("justgoal", "atrex", "december", "remote_followup", "episode_followup", "mixed_followup"):
        rows = [r for r in out if r["assignment"] == name and r["state"] == "possible"]
        dump(f"sample_{name}.jsonl", rows)
        print(name, len(rows))


if __name__ == "__main__":
    main()
