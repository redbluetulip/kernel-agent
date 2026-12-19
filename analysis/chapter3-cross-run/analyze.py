"""Rebuild the Chapter 3 tables from the frozen archive and coding decisions."""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "Kernel_Trace"
CONFIG = json.loads((HERE / "coding.json").read_text(encoding="utf-8"))
MIN_WINDOW = 4


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def numbered(spec):
    numbers = []
    for item in spec.split(","):
        bounds = [int(part) for part in item.split("-")]
        numbers.extend(range(bounds[0], bounds[-1] + 1))
    return numbers


def write_csv(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def archive_url(run, path):
    return f"../../../Kernel_Trace/{run}/{path}"


def read_run(path, config):
    run = path.name
    roster = [json.loads(line) for line in (path / "submissions.jsonl")
              .read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    summary = read_json(path / "final" / "summary.json")
    metadata = read_json(path / "run.json")
    snapshots = sorted(int(p.name) for p in path.iterdir()
                       if p.is_dir() and len(p.name) == 4 and p.name.isdigit())
    assert snapshots == [s["submission"] for s in roster]
    assert metadata["submissions"] == len(roster)
    labels = {n: label for spec, label in config.get("overrides", {}).items()
              for n in numbered(spec)}
    annotated = {n for item in config["revisits"] for n in numbered(item["ids"])}
    first_request, first_scored, first_label = {}, {}, {}
    records = []
    for s in roster:
        n = s["submission"]
        folder = f"{n:04d}"
        assert s == read_json(path / folder / "submission.json"), (run, n)
        for name, digest in s["source_files_sha256"].items():
            source = path / folder / "source" / name
            assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, source
        identity = s["source_sha256"]
        status = s["status"]
        score = s.get("speedup")
        started = s.get("measurement_state") != "not_started"
        label = first_label.setdefault(identity, labels.get(n, config.get("default", "")))
        if n in labels:
            assert label == labels[n], (run, n, label, labels[n])
        if score is not None:
            assert s["full_workload_correct"] and score > 0 and started
            if s.get("raw_measured_speedup") is not None:
                assert abs(s["raw_measured_speedup"] - score) < 1e-9, (run, n)
            normalized = path / folder / "evaluation" / "normalized.json"
            if normalized.exists():
                assert read_json(normalized)["all_pass"], (run, n)
        earlier_request = first_request.get(identity)
        assert bool(earlier_request) == bool(s.get("same_source_prior_submissions")), (run, n)
        if started:
            first_request.setdefault(identity, n)
        earlier_scored = first_scored.get(identity)
        if score is not None:
            first_scored.setdefault(identity, n)
        raw = s.get("raw_evaluation")
        if raw and not (path / raw).exists():
            raw = None
        workloads = s["workloads"]
        evidence = (
            "full score" if score is not None else
            "not started" if not started else
            "some workloads passed" if workloads.get("passed") else
            "no successful execution established"
        )
        records.append(dict(
            run=run, submission=n, bundle_sha256=identity,
            prior_started_request=earlier_request, prior_scored_request=earlier_scored,
            new_scored_source=score is not None and earlier_scored is None,
            source_route=label, computation_route="+".join(dict.fromkeys(
                part.split("/")[0] for part in label.split("+") if "/" in part and part != "probe/diagnostic")),
            evaluation_status=status, execution_evidence=evidence, evaluation_started=started,
            measurement_state=s.get("measurement_state"), search_score=score,
            controller_score=s.get("recorded_score"), workloads_expected=workloads["expected"],
            workloads_reported=workloads["reported"], workloads_passed=workloads["passed"],
            submitted_at=s.get("submitted_at_utc"), finished_at=s.get("finished_at_utc"),
            active_seconds_at_receipt=s.get("search_active_seconds_at_receipt"),
            documented_revisit=n in annotated,
            source=archive_url(run, folder + "/source/"), error=s.get("error"),
            submission_record=archive_url(run, folder + "/submission.json"),
            receipt=archive_url(run, raw) if raw else "",
        ))
    assert sum(r["search_score"] is not None for r in records) == metadata["scored_submissions"]
    return records, metadata, summary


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


def classify_run(run, records, metadata, final):
    cfg = CONFIG[run]
    scored = [r for r in records if r["search_score"] is not None]
    max_score = max((r["search_score"] for r in scored), default=None)
    anchor = cfg.get("anchor")
    primary = records[anchor - 1] if anchor else None
    alternative = (next(r for r in scored if r["search_score"] >= 0.90 * max_score)
                   if scored and primary else None)
    peak = max(scored, key=lambda r: r["search_score"]) if scored else None
    peak_scores = [r["search_score"] for r in scored if r["bundle_sha256"] == peak["bundle_sha256"]] if peak else []
    run_metrics = dict(
        run=run, label=cfg["label"], operator=metadata["task"].split("_")[0].upper(), setting=cfg["setting"],
        model=metadata["model"], effort=metadata["effort"], budget_hours=metadata["max_effective_seconds"] / 3600,
        used_active_minutes=metadata["used_effective_seconds"] / 60, stop_reason=metadata.get("stop_reason"),
        workload_count=metadata["workload_count"], shape_count=metadata["shape_count"],
        requests=len(records), scored=len(scored),
        retests=sum(r["prior_started_request"] is not None for r in records if r["evaluation_started"]),
        unstarted=sum(not r["evaluation_started"] for r in records),
        statuses="; ".join(f"{k}={v}" for k, v in sorted(Counter(r["evaluation_status"] for r in records).items())),
        search_peak=max_score, search_peak_version=peak["submission"] if peak else None,
        search_peak_first_version=next(r["submission"] for r in scored if r["bundle_sha256"] == peak["bundle_sha256"]) if peak else None,
        peak_source_scored_count=len(peak_scores), peak_source_score_min=min(peak_scores, default=None),
        selected_submission=final.get("selected_submission"), independent_final=final.get("final_geomean_speedup"),
        final_status=final.get("status"), final_repetitions=len(final.get("independent_repetition_speedups", [])),
        baseline_rationale=cfg["reason"], reserved="default" not in cfg,
        historical_revisits=" ".join(item["note"] for item in cfg["revisits"]),
        analysis_link=archive_url(run, "analysis/SEARCH_FOCUS.md"),
        detailed_analysis_link=archive_url(run, "analysis/REPORT.md"),
        final_link=archive_url(run, "final/summary.json"),
        evidence_links="; ".join(r["submission_record"] for r in records if r["submission"] in cfg["key"]),
    )
    scenarios = [("primary", primary), ("peak90", alternative), ("matched", primary)]
    return [dict(run_metrics, scheme=scheme, **window_metrics(records, base, scheme))
            for scheme, base in scenarios]


def pct(x):
    return "—" if x is None else f"{x:.1f}%"


def speed(x):
    return "—" if x is None else f"{x:.2f}×"


def report_table(rows):
    table = [
        "# Run-level evidence",
        "",
        "The 20 rows cover every archived run. Fractions count the modal route among first-scored source identities. "
        "The coarse count follows the fine count in parentheses. Short windows are displayed for audit. "
        "Panel A requires four identities in each window. Panel B requires four late identities. "
        "Both late gains are running-best gains relative to the opening incumbent. "
        "The first uses first-scored source identities and the second uses all search receipts. "
        "The early gain uses all search receipts between its first score and the anchor. "
        "Independent final values use their own recorded verification protocols.",
        "",
        "| Run and setting | Coverage and archive outcome | Anchor and windows | Early → late mode share | "
        "Late alternatives and historical revisits | Early gain · late new / all | Search peak / independent final | Evidence |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        run = row["run"]
        n_early = row.get("early_fine_n", 0)
        n_late = row.get("late_fine_n", 0)
        if row["reserved"]:
            inclusion = "Reserved case"
        elif row.get("paired"):
            inclusion = "A and B"
        elif row.get("late_eligible"):
            inclusion = f"B only (early n={n_early})"
        elif row.get("baseline"):
            inclusion = f"Coverage only (early n={n_early}, late n={n_late})"
        else:
            inclusion = "Coverage only (no full pass)"
        anchor = row.get("baseline")
        window = (f"[{anchor:04d}]({archive_url(run, f'{anchor:04d}/submission.json')}) "
                  f"{speed(row['baseline_score'])}. {row['early_window']} → {row['late_window'] or 'none'}."
                  if anchor else "—")
        shares = " → ".join(
            f"{row[f'{phase}_fine_mode_n']}/{row[f'{phase}_fine_n']} "
            f"({row[f'{phase}_coarse_mode_n']}/{row[f'{phase}_coarse_n']})"
            if row.get(f"{phase}_fine_n") else "—" for phase in ("early", "late"))
        routes = ""
        if n_late:
            modes = row["late_fine_modes"].replace("; ", " · ")
            routes = (f"{modes}. {row['late_fine_alternative_new_n']} fine / "
                      f"{row['late_coarse_alternative_new_n']} coarse new alternatives. "
                      f"{row['late_repeat_requests']} late repeat requests. ")
        routes += row["historical_revisits"] or "—"
        final = (speed(row["independent_final"]) if row["independent_final"] is not None
                 else (row["final_status"] or "absent").replace("_", " "))
        source_links = " · ".join(f"[{int(path.split('/')[-2]):04d}]({path})"
                                 for path in row["evidence_links"].split("; "))
        unstarted = f" · {row['unstarted']} unstarted" if row["unstarted"] else ""
        statuses = row["statuses"].replace("; ", " · ")
        coverage = (f"**{inclusion}**. {row['scored']}/{row['requests']} scored · {row['retests']} repeat requests"
                    f"{unstarted}. {row['baseline_rationale']} Archive status counts {statuses}.")
        table.append(
            f"| **{row['label']}** · {row['setting']} · {row['budget_hours']:.0f} h | {coverage} | {window} | "
            f"{shares} | {routes} | {pct(row.get('early_gain_from_first_score_pct'))} · "
            f"{pct(row.get('late_new_gain_pct'))} / {pct(row.get('late_receipt_gain_pct'))} "
            f"| {speed(row['search_peak'])} / {final} | [Focus]({row['analysis_link']}) · "
            f"[Versions]({row['detailed_analysis_link']}) · {source_links} · [Final]({row['final_link']}) |")
    (HERE / "run_evidence.md").write_text("\n".join(table) + "\n", encoding="utf-8")


def print_sensitivity(rows):
    primary = {r["run"] for r in rows if r["scheme"] == "primary" and r.get("paired")}
    for scheme in ("primary", "peak90", "matched"):
        paired = [r for r in rows if r["scheme"] == scheme and r.get("paired")]
        common = [r for r in paired if r["run"] in primary]
        for res in ("fine", "coarse"):
            for label, group in [("all", paired), ("common", common)]:
                if not group:
                    continue
                changes = [r[f"{res}_share_change"] for r in group]
                print(scheme, res, label, len(group),
                      Counter("increase" if d > 1e-9 else "decrease" if d < -1e-9 else "tie" for d in changes),
                      "median early/late", median(r[f"early_{res}_share"] for r in group),
                      median(r[f"late_{res}_share"] for r in group))


def main():
    assert set(CONFIG) == {path.parent.name for path in ARCHIVE.glob("*/submissions.jsonl")}
    all_records, all_runs = [], []
    for run, config in CONFIG.items():
        records, metadata, final = read_run(ARCHIVE / run, config)
        all_runs.extend(classify_run(run, records, metadata, final))
        all_records.extend(records)
    primary = [r for r in all_runs if r["scheme"] == "primary"]
    write_csv("candidate_routes.csv", all_records)
    write_csv("run_metrics.csv", all_runs)
    report_table(primary)
    print("Archive", len(primary), sum(r["requests"] for r in primary))
    active = [r for r in primary if not r["reserved"]]
    print("Cross-run inventory", len(active), sum(r["requests"] for r in active),
          sum(r["scored"] for r in active), "repeat requests", sum(r["retests"] for r in active))
    for r in active:
        print(r["label"], r.get("baseline"), r.get("early_fine_n"), r.get("late_fine_n"),
              pct((r.get("early_fine_share") or 0) * 100), pct((r.get("late_fine_share") or 0) * 100),
              pct((r.get("early_coarse_share") or 0) * 100), pct((r.get("late_coarse_share") or 0) * 100),
              pct(r.get("late_new_gain_pct")), pct(r.get("late_receipt_gain_pct")))
    print_sensitivity(all_runs)


if __name__ == "__main__":
    main()
