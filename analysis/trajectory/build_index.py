"""Index historical records. Run from the workspace root with Python 3.10+."""

import argparse
import collections
import csv
import json
import math
import re
from pathlib import Path

W = Path.cwd()
OUT = Path(__file__).resolve().parents[1] / "01_盘点"
EX = W / "experiments"
AN = W / "analysis"
RUNS, EVENTS, ISSUES = {}, [], []


def rel(path):
    path = Path(path)
    return path.relative_to(W).as_posix() if path.is_relative_to(W) else path.as_posix()


def ref(path, selector=None):
    return {"path": rel(path), "selector": selector}


def load(path, default=None):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        ISSUES.append({"path": rel(path), "error": type(exc).__name__})
        return default


def lines(path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        for line, value in enumerate(handle, 1):
            if not value.strip():
                continue
            try:
                yield line, json.loads(value)
            except ValueError:
                ISSUES.append({"path": rel(path), "line": line, "error": "invalid_json"})


def write_jsonl(path, items):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_json(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def present(*paths):
    return [rel(p) for p in paths if p and p.exists()]


def new(run_id, campaign, task, harness, tier, path, **fields):
    if run_id in RUNS:
        raise ValueError(f"Duplicate run: {run_id}")
    row = dict(run_id=run_id, campaign=campaign, task=task, harness=harness,
               tier=tier, source=rel(path), **fields)
    RUNS[run_id] = row
    return row


def event(run, kind, path, selector=None, **fields):
    EVENTS.append(dict(run_id=run["run_id"], kind=kind, evidence=ref(path, selector), **fields))


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def gpu(result):
    before = (result.get("gpu_telemetry") or {}).get("before")
    return before.split(",")[0].strip() if isinstance(before, str) else None


def perf(run, path, selector, data, *, event_id=None, phase="search", state=None,
         source=None, score=None, score_kind=None, **fields):
    workload = data.get("shapes") or data.get("workload_feedback") or data.get("rows")
    if not workload:
        workload = data.get("latency_us_by_shape") or data.get("latencies_us")
    run["hardware"] = run.get("hardware") or gpu(data)
    event(run, "measurement", path, selector, event_id=event_id, phase=phase,
          all_pass=data.get("all_pass"), status=state, source_artifact=source,
          score=number(score), score_kind=score_kind, workloads=workload, **fields)


def native(run, path, extract_atrex_full_suite=False):
    """Extract observable records without duplicating historical message text or args."""
    for n, row in lines(path):
        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        kind, subtype = row.get("type"), payload.get("type")
        fields = dict(timestamp=row.get("timestamp"), native_type=kind, native_subtype=subtype,
                      role=payload.get("role"), channel=payload.get("channel"))
        if kind == "response_item" and subtype in ("function_call", "custom_tool_call", "function_call_output", "custom_tool_call_output"):
            label = "tool_output" if subtype.endswith("_output") else "tool_call"
            event(run, label, path, n, call_id=payload.get("call_id"), tool=payload.get("name"), **fields)
            if label == "tool_output" and extract_atrex_full_suite:
                output = payload.get("output")
                parts = [output] if isinstance(output, str) else [
                    x.get("text", "") for x in output or [] if isinstance(x, dict)
                ] if isinstance(output, list) else []
                text = "\n".join(parts)
                header = re.search(r"(?m)^\[sandbox\] gateway_kind=run job_ids=(ev_[\w,]+)", text)
                result = re.search(r"(?m)^\[test_kernel\] RESULT_JSON=(\{.+\})\s*$", text)
                if header and result:
                    try:
                        record = json.loads(result.group(1))
                    except ValueError:
                        continue
                    if "all_pass" not in record:
                        continue
                    perf(run, path, n, record, event_id=record.get("eval_id") or f"L{n}", score=record.get("performance_score"),
                         score_kind=record.get("performance_objective"), source_sha=record.get("kernel_sha256"),
                         timestamp=row.get("timestamp"), evaluator_job_ids=header.group(1).split(","),
                         measurement_scope="archived full-suite gateway return; source mapping not inferred")
        elif kind == "event_msg" and subtype == "token_count":
            info = payload.get("info") or {}
            event(run, "usage", path, n, cumulative=info.get("total_token_usage"),
                  delta=info.get("last_token_usage"), **fields)
        elif kind in ("compacted", "turn_context") or (kind == "response_item" and subtype in ("message", "reasoning")):
            event(run, "context" if kind != "response_item" else subtype, path, n, **fields)


def rpc(run, path):
    for n, row in lines(path):
        msg = next((row[x] for x in ("message", "payload", "value", "data") if isinstance(row.get(x), dict)), row)
        method = msg.get("method")
        params = msg.get("params") or {}
        if not isinstance(params, dict):
            continue
        item = params.get("item") or {}
        if method in ("item/started", "item/completed") and item.get("type"):
            event(run, "rpc_item", path, n, rpc=method, event_id=item.get("id"),
                  item_type=item.get("type"), status=item.get("status"), turn_id=params.get("turnId"))
        elif method in ("thread/tokenUsage/updated", "turn/completed", "thread/compacted"):
            event(run, "rpc_event", path, n, rpc=method, turn_id=params.get("turnId"), usage=params.get("tokenUsage"))


def portable(run_path):
    marker = "/experiments/"
    path = "/" + run_path.replace("\\", "/").lstrip("/")
    return EX / path.split(marker, 1)[-1] if marker in path else None


def justgoal():
    base = EX / "local-justgoal-fixed-eval-20261103"
    package = base / "trajectory-attempts-full-20261104"
    for index, row in enumerate(load(package / "sessions.json", [])):
        group = row["group"]
        if group == "information":
            continue  # later full mirrors are primary
        slug = row["slug"]
        view = package / "sessions" / slug
        raw = portable(row["source_run"]) or view
        manifest = load(raw / "manifest.json", {})
        final = load(raw / "final.json", {})
        nm = load(view / "manifest.json", {}).get("native", {})
        trace = view / nm.get("copy", "raw/native-rollout.jsonl")
        run = new("JG/" + slug, base.name, manifest.get("task") or row["run_name"].split("-")[0],
                  "JustGoal/Codex", "formal" if group in ("astra", "luna") else "preflight", raw,
                  model=row.get("model"), effort=row.get("effort"), status=row.get("status"),
                  stop=final.get("stop_reason"), usage=final.get("usage"), budget_tokens=final.get("budget_tokens"),
                  active_s=final.get("active_elapsed_s"), queue_s=final.get("gpu_queue_wait_s"),
                  limits={k: manifest.get(k) for k in ("max_active_seconds", "max_budget_tokens", "max_wall_seconds")},
                  shape_ids=manifest.get("shape_ids"), session=row.get("session_id"), selected=final.get("selected_source_sha256"),
                  protocol="fixed baseline; equal-weight geometric mean across tested shapes",
                  metadata=ref(package / "sessions.json", f"/{index}"),
                  artifacts=present(trace, raw / "manifest.json", raw / "final.json", raw / "final-validation", view))
        native(run, trace)
        measured = set()
        for n, attempt in lines(view / "attempts.jsonl"):
            ae = attempt.get("action_reference") or {}
            diff = attempt.get("diff") or {}
            if not diff and (view / "diffs" / f'{attempt.get("attempt_id")}.diff').is_file():
                diff = {"copy": f'diffs/{attempt.get("attempt_id")}.diff'}
            aid = attempt.get("attempt_id")
            version = attempt.get("version")
            event(run, "attempt", view / "attempts.jsonl", n, event_id=aid, version=version,
                  source_sha=attempt.get("source_sha256"), entry_sha=attempt.get("entry_sha256"),
                  source_hash_verified=attempt.get("tree_hash_verified"),
                  exact_tree_seen_earlier=attempt.get("exact_tree_seen_earlier"),
                  raw_action=ref(trace, ae.get("line")) if ae.get("line") else None,
                  diff=ref(view / diff["copy"]) if diff.get("copy") else None)
            for test in attempt.get("measurements", []):
                eid = test["id"]
                if eid in measured:
                    continue
                measured.add(eid)
                folder = raw / "evaluations" / eid
                source = folder / "source"
                path = folder / "record.json"
                copied = (test.get("record") or test.get("complete_record") or {}).get("copy")
                if not path.is_file() and copied:
                    path = view / copied
                data = load(path, {})
                if not data:
                    path = view / "attempts.jsonl"
                results = test.get("results") or {}
                measures = results.get("performance") or {}
                result = data or {"all_pass": (results.get("correctness") or {}).get("all_pass"),
                                  "shapes": measures.get("shapes")}
                start = number(data.get("gpu_acquired_at"))
                end = number(data.get("finished_at"))
                perf(run, path, n if not data else "/", result, event_id=eid,
                     phase="search" if test.get("mode") == "evaluate" else "profile",
                     score=data.get("speedup", measures.get("speedup")), score_kind="baseline/candidate speedup",
                     source=rel(source) if source.is_dir() else None, source_sha=attempt.get("source_sha256"),
                     version=version, attempt=aid, queue_s=data.get("queue_wait_s"),
                     returned=ref(trace, test["output_event"].get("line")) if test.get("output_event") else None,
                     gpu_s=end - start if start is not None and end is not None and end >= start else None,
                     gpu_scope="acquisition-to-finish wall interval" if start is not None and end is not None else None)
        if isinstance(final.get("validation"), dict):
            v = final["validation"]
            perf(run, raw / "final.json", "/validation", v, event_id="selected_validation",
                 phase="final", score=v.get("speedup"), score_kind="baseline/candidate speedup",
                 source_sha=run["selected"])


def info_study():
    for base in sorted(EX.glob("local-kernel-information-astra-medium-20261104*")):
        for raw in sorted((base / "runs").glob("*/manifest.json")):
            folder = raw.parent
            manifest, final = load(raw, {}), load(folder / "final.json", {})
            job = manifest.get("job", {})
            status = load(folder / "status.json", {})
            traces = [folder / x for x in load(folder / "trace-index.json", [])]
            if not traces:
                traces = sorted((folder / "traces").glob("*.jsonl"))
            run = new("INFO/" + folder.name, base.name, job.get("task"), job.get("arm"), "formal", folder,
                      model=manifest.get("model"), effort=manifest.get("effort"), status=final.get("stop_reason") or status.get("status") or "partial_or_empty",
                      stop=final.get("stop_reason"), usage=final.get("usage"), limits=manifest.get("limits"),
                      budget_tokens=final.get("budget_tokens"), shape_ids=[job.get("shape")], metadata=ref(raw),
                      protocol="fixed strong baseline, single shape; diagnostics by arm",
                      artifacts=present(*traces, folder / "turns.json", folder / "selection.json", folder / "final.json", base / "final-validation"))
            for trace in traces:
                native(run, trace)
            if not traces:
                rpc(run, folder / "events.jsonl")
            for v in sorted((folder / "evaluations").glob("*/visible.json")):
                p = v.with_name("private.json")
                private, visible = load(p, {}), load(v, {})
                values = private.get("evaluation") or load(v.with_name("evaluation.json"), {}) or visible
                start, end = number(private.get("gpu_acquired_monotonic")), number(private.get("finished_monotonic"))
                perf(run, p if private else v, "/evaluation" if private else "/", values, event_id=v.parent.name,
                     score=values.get("speedup"), score_kind="baseline/candidate speedup",
                     source=rel(v.parent / "source"), source_sha=visible.get("source_sha256"),
                     gpu_s=end - start if start is not None and end is not None and end >= start else None,
                     gpu_scope="lock hold incl. profile", queue_s=private.get("queue_wait_s"),
                     profile_status=(private.get("profile") or {}).get("status"), visible=ref(v))


def shape_harness():
    base = EX / "shape-harness-vs-serial"
    for state in sorted(base.glob("prepared*/runs/*/state.json")):
        folder = state.parent
        s, cf, final = load(state, {}), load(folder / "config.json", {}), load(folder / "final.json", {})
        config = cf.get("task") or {}
        agent = cf.get("agent") or {}
        search = cf.get("search") or {}
        name = folder.parents[1].name
        run = new(f"SH/{name}/{folder.name}", name, config.get("id") or folder.name.rsplit("-", 2)[0],
                  search.get("workflow") or folder.name.rsplit("-", 2)[1], "formal", folder,
                  status=s.get("status"), stop=s.get("stop_reason"), model=agent.get("model"),
                  effort=agent.get("effort"), usage=s.get("used"), limits=cf.get("limits"), shape_ids=config.get("shape_ids"),
                  active_s=s.get("search_active_seconds"), queue_s=s.get("search_queue_seconds"), selected=final.get("selected_id"),
                  final_score=final.get("final_geomean_speedup"), protocol="trusted isolated workload suite; log aggregate",
                  metadata=ref(folder / "config.json"), artifacts=present(state, folder / "events.jsonl", folder / "final.json",
                             folder / "implementation.json", folder / "selection.json", folder / "agent_calls", folder / "archive"))
        for n, row in enumerate(s.get("candidates", [])):
            event(run, "candidate", state, f"/candidates/{n}", event_id=row.get("id"), source_sha=row.get("source_sha256"),
                  parent_id=row.get("parent_id"), parent_kind="controller_provenance",
                  source_artifact=rel(folder / row["source_dir"]) if row.get("source_dir") else None)
        ledger = folder / "events.jsonl"
        for line, row in lines(ledger):
            kind = row.get("type")
            record = folder / row["record"] if row.get("record") else None
            fields = dict(event_id=row.get("id") or row.get("profile_id") or row.get("check_id"),
                          source_sha=row.get("source_sha256"), gpu_s=row.get("gpu_seconds"), queue_s=row.get("queue_seconds"),
                          active_s=row.get("search_active_seconds"), timestamp=row.get("at"),
                          episode_id=row.get("episode_id"), candidate_id=row.get("candidate_id"))
            if kind == "evaluation":
                data = load(record / "evaluation.json", {}) if record else {}
                full = {"all_pass": row.get("all_pass"), "shapes": data.get("shapes") or row.get("latencies_us"),
                        "gpu_telemetry": data.get("gpu_telemetry")}
                raw_speedup = number(data.get("speedup"))
                final_log = math.log(raw_speedup) if raw_speedup and raw_speedup > 0 and row.get("phase") == "final" else None
                perf(run, ledger, line, full, phase=row.get("phase", "search"),
                     state=row.get("status"), source=rel(record / "source") if record else None,
                     score=row.get("log_score", final_log), score_kind="log aggregate speedup",
                     parent_id=row.get("parent_id"), duplicate_source=row.get("duplicate_source"),
                     raw_result=ref(record / "evaluation.json") if record else None, **fields)
            else:
                event(run, kind or "controller_event", ledger, line, status=row.get("status"),
                      all_pass=row.get("all_pass"), record=ref(record) if record else None, **fields)
        for n, call in enumerate(s.get("agent_calls", [])):
            record = folder / "agent_calls" / call["id"]
            event(run, "agent_episode", state, f"/agent_calls/{n}", episode_id=call["id"], usage=call.get("usage"),
                  usage_scope=call.get("usage_scope"), parent_id=call.get("parent_id"), parent_kind="controller_provenance",
                  decision=ref(record / "decision.json"), trace=ref(record / "trace") if (record / "trace").exists() else None)
            for trace in sorted((record / "trace").glob("*.jsonl")):
                if trace.name == "protocol.jsonl":
                    rpc(run, trace)
                else:
                    native(run, trace)


def atrex_trials():
    archive = AN / "luna-medium-20261021"
    views = archive / "analysis-output" / "trajectory-review-v2" / "data"
    for path in sorted(views.glob("batch*--*.json")):
        d = load(path, {})
        raw = archive / d["run_dir"]
        result = d["result"]
        run = new("A800/" + d["id"], archive.name, d["operator"], d["method"], "formal", raw,
                  model=result.get("model"), effort=result.get("effort"), hardware="A800 (task packaging)",
                  status=d.get("status"), usage=d.get("tokens"), selected=d.get("selected"),
                  contract_flag=d.get("selected_contract_issue"),
                  protocol="A800 Atrex gateway, objective as logged; selected contract risks are separately flagged",
                  metadata=ref(raw / "result.json"), artifacts=present(path, raw / "result.json", archive / "gateway" / "jobs"))
        for trace in d["traces"]:
            native(run, archive / trace["file"])
        for n, t in enumerate(d["trials"]):
            data = t.get("metrics") or {}
            perf(run, path, f"/trials/{n}/metrics", data, event_id=str(t["trial"]),
                 source=rel(archive / t["code_path"]) if t.get("code_path") else None,
                 source_sha=t.get("hash"), score=data.get("performance_score"), score_kind=data.get("performance_objective"),
                 queue_s=t.get("queue_seconds_sum"), gpu_s=t.get("execution_seconds_sum"),
                 gpu_scope="sum gateway job elapsed, not device busy time", evaluator_refs=t.get("sources"), refs_job_ids=t.get("job_ids"))


def atrex_remote():
    base = EX / "luna-medium-remaining-20261022-retry1" / "remote-final-20261022"
    for f in sorted(base.glob("runs/*/*/result.json")):
        d = load(f, {})
        raw, traces = f.parent, present(f.parent / "native-rollout.jsonl")
        for problem in raw.glob("kernel_opt*"):
            traces.extend(present(problem / ".aka-agent-sessions", problem / ".atrex_long_horizon"))
        run = new("A800-retry/" + d.get("method", raw.parent.name) + "/" + raw.name, base.parent.name,
                  raw.name, d.get("method"), "formal", raw, model=d.get("model"), effort=d.get("effort"),
                  hardware="A800 (task packaging)", status=d.get("status"),
                  wall_s=d.get("elapsed_seconds") or (d.get("process") or {}).get("elapsed_seconds"),
                  usage=(d.get("trace") or {}).get("usage"), protocol="A800 remote frozen task; evaluator objective as archived",
                  metadata=ref(f), artifacts=traces)
        if (raw / "native-rollout.jsonl").is_file():
            native(run, raw / "native-rollout.jsonl")
        for n, ep in enumerate(d.get("episodes", [])):
            attempt = ep.get("attempt") or {}
            trace = ep.get("trace") or {}
            event(run, "agent_episode", f, f"/episodes/{n}", episode_id=attempt.get("episode"),
                  parent_id=attempt.get("base_commit"), parent_kind="git_episode_base",
                  source_revision=attempt.get("candidate_commit"), status=attempt.get("status"),
                  accepted=attempt.get("accepted"), session=attempt.get("session_id"), usage=trace.get("usage"))
            for p in sorted(raw.glob("kernel_opt*/.atrex_long_horizon/episodes/*/attempt.json")):
                if str(attempt.get("episode", 0)).zfill(4) != p.parent.name.removeprefix("e"):
                    continue
                native(run, p.parent / "native-rollout.jsonl", extract_atrex_full_suite=True)
                candidate = p.parent / "public-candidate.json"
                if candidate.is_file():
                    archived = p.parent / "archive" / "worktree_files" / "kernel.py"
                    event(run, "candidate", candidate, "/", event_id=attempt.get("candidate_commit"),
                          parent_id=attempt.get("base_commit"), parent_kind="git_episode_base",
                          source_artifact=rel(archived) if archived.is_file() else None)
                for journal in sorted(p.parent.glob("*.jsonl")):
                    if journal.name == "native-rollout.jsonl":
                        continue
                    for line, record in lines(journal):
                        event(run, "episode_record", journal, line, native_type=record.get("type"), episode_id=attempt.get("episode"))
        for n, t in enumerate(d.get("trials", [])):
            ev = t.get("evaluation") or {}
            m = ev.get("result") or {}
            trial_no = t.get("trial", n + 1)
            tf = raw / "trials" / f"t{trial_no:02d}" / "eval.result.json"
            perf(run, tf if tf.is_file() else f, "/result" if tf.is_file() else f"/trials/{n}/evaluation/result", m,
                 event_id=str(trial_no), score=m.get("performance_score"), score_kind=m.get("performance_objective"),
                 source_sha=ev.get("kernel_sha256"), status_metadata=ev.get("returncode"),
                 source=rel(tf.parent / "kernel.py") if (tf.parent / "kernel.py").is_file() else None)


def atrex_local():
    for base in sorted(EX.glob("local-episode-trials-*")):
        for f in sorted(base.glob("runs/*/*/trials.json")):
            p, rows = f.parent, load(f, [])
            task, repeat = p.parent.name, p.name
            finish = load(p / "finished.json", {})
            traces = sorted((base / "traces" / task / repeat).glob("*.jsonl"))
            run = new(f"AT/{base.name}/{task}/{repeat}", base.name, task, "Atrex full episode", "formal", p,
                      model="gpt-6-luna", effort="medium", hardware="RTX 4060 Laptop (task packaging)",
                      status=finish.get("status", "partial_or_empty"), protocol="local capture, evaluator objective as logged",
                      metadata=ref(f), artifacts=present(f, p / "finished.json", *traces))
            for trace in traces:
                native(run, trace)
            for a in sorted(p.glob("kernel_opt*/.atrex_long_horizon/episodes/*/attempt.json")):
                d = load(a, {})
                event(run, "agent_episode", a, "/", episode_id=d.get("episode"), status=d.get("status"),
                      accepted=d.get("accepted"), parent_id=d.get("base_commit"), parent_kind="git_episode_base",
                      source_revision=d.get("candidate_commit"), session=d.get("session_id"), reported_token_count=d.get("tokens"))
            for n, row in enumerate(rows):
                for i, m in enumerate(row["measurements"]):
                    data = m.get("result") or {}
                    origin = m.get("capture") or ""
                    capture = portable(origin)
                    tick = origin.rsplit("/", 1)[-1].split("-", 1)[0]
                    perf(run, f, f"/{n}/measurements/{i}", data, event_id=f'{row["trial"]}.{i + 1}',
                         first_submitted_at=row.get("first_submitted_at"),
                         order=int(tick) if tick.isdigit() else None, source_sha=row.get("source_identity"),
                         phase="check" if m.get("correctness_only") is True else "search",
                         score=data.get("performance_score"), score_kind=data.get("performance_objective"),
                         source=rel(capture) if capture and capture.exists() else None, capture_origin=origin)
    base = EX / "local-full-fused-luna-medium-20261022" / "trajectory-review-20261023"
    path = base / "trajectory-data.json"
    d = load(path, {})
    for arm in ("atrex_full", "simple_loop"):
        run = new("FUSED/" + arm, base.parent.name, "fused_add_rms_norm", arm, "formal", base,
                  model="gpt-6-luna", effort="medium", hardware="RTX 4060 Laptop (task packaging)",
                  status="archived_snapshot", protocol="opaque-shape arithmetic speedup; carry-forward identified",
                  metadata=ref(path), artifacts=present(path, base / "evidence"))
        for n, s in enumerate(d.get("sessions", [])):
            if s["arm"] != arm:
                continue
            if isinstance(s.get("source"), str):
                native(run, base / s["source"])
            event(run, "agent_episode", path, f"/sessions/{n}", episode_id=s.get("episode"), session=s.get("id"), usage=s.get("usage"))
        if arm == "atrex_full":
            for n, ep in enumerate(d.get("episodes", [])):
                m = ep.get("performance") or {}
                perf(run, path, f"/episodes/{n}/performance", m, event_id=str(ep.get("episode")),
                     phase="carried_incumbent" if m.get("measurement_source") == "canonical_incumbent_carry_forward" else "episode_outcome",
                     score=m.get("performance_score"), score_kind=m.get("performance_objective"),
                     state=ep.get("status"), source_attempt=ref(base / ep["source_attempt"]) if ep.get("source_attempt") else None)
        else:
            for n, t in enumerate(d.get("simple_trials", [])):
                m = t.get("result") or {}
                perf(run, path, f"/simple_trials/{n}/result", m, event_id=str(t["trial"]),
                     score=m.get("performance_score"), score_kind=m.get("performance_objective"),
                     source_sha=t.get("kernel_sha256"), base_trial=t.get("base_trial"), no_source_change=t.get("no_source_change"))


def kernelbench():
    base = AN / "kernelbench_hard" / "topk"
    for f in sorted(base.glob("raw/legacy/*/result.json")):
        r = load(f, {})
        p = f.parent
        run = new("TOPK-legacy/" + p.name, "kernelbench-hard-topk-legacy", "05_topk_bitonic", r.get("harness"),
                  "external", p, model=r.get("model"), effort=r.get("reasoning_effort"), usage=r.get("usage"),
                  wall_s=r.get("elapsed_seconds"), status="completed" if r.get("session_complete") else "partial",
                  protocol="published terminal peak_fraction", metadata=ref(f), artifacts=present(f, p / "transcript.jsonl", p / "solution.py"))
        peak = r.get("peak_fraction")
        try:
            peak = float(peak)
        except (ValueError, TypeError):
            peak = None
        perf(run, f, "/", {"all_pass": r.get("correct")}, phase="final", score=peak, score_kind="peak_fraction",
             source=rel(p / "solution.py") if (p / "solution.py").is_file() else None)
        native(run, p / "transcript.jsonl")
    inventory = base / "processed" / "topk_run_inventory.csv"
    traces = collections.defaultdict(list)
    for p in sorted((base / "raw" / "current_traces").glob("**/*.jsonl")):
        traces[p.stem].append(p)
    with inventory.open(encoding="utf-8-sig", newline="") as handle:
        for n, r in enumerate(csv.DictReader(handle), 2):
            rid = r.get("run_id") or r.get("trace_path") or str(n)
            if str(r.get("dataset") or r.get("source")).lower() == "legacy" or any(rid in k for k in RUNS if k.startswith("TOPK-legacy/")):
                continue
            d = base / "raw" / "current_details" / (rid + ".json")
            paths = traces.get(rid, [])
            run = new("TOPK-catalog/" + rid, "kernelbench-hard-topk-catalog", "05_topk_bitonic", r.get("harness"),
                      "external" if paths else "catalog", inventory, model=r.get("model"),
                      status=r.get("analysis_eligibility"), hardware=paths[0].parent.name if paths and paths[0].parent.name in ("b200", "h100", "rtx3090") else None,
                      metadata=ref(inventory, n), artifacts=present(d, *paths), protocol="published catalog score; verify primary regrade")
            for path in paths:
                for line, row in lines(path):
                    native_type = row.get("type")
                    event(run, "external_record", path, line, native_type=native_type)


def misc():
    batches = {
        "e1-shape-conflict-construction-20261105-timing-v2": ("protocol_and_measurement_only", "construction/qualification; synthetic or static candidates"),
        "local-e1-atrex-vs-codex-astra-medium-20261105": ("linked_wsl", "run details in HISTORICAL_WSL snapshot"),
        "justgoal-shape-qualification": ("protocol_and_measurement_only", "qualification suite"),
        "local-continuous30-luna-medium-20261029": ("waiting_at_last_observation", "run status checkpoint, campaign waiting for ten tasks"),
        "luna-medium-remaining-20261022": ("superseded", "retry1 mirror supplies formal runs"),
        "task-shapes-20261103": ("protocol_and_measurement_only", "task shapes"),
        "r3_feedback": ("preparation_or_aggregates", "no native run index imported"),
    }
    for name, (status, note) in batches.items():
        folder = EX / name
        new("BATCH/" + name, name, None, None, "catalog", folder, status=status, protocol=note,
            artifacts=present(folder / "status.json", folder / "README.md", folder / "shape-manifest.json"))
    for name in ("atrex", "kda", "k-search"):
        folder = EX / "open-kernel-agents" / name
        new("SMOKE/" + name, "open-kernel-agents", None, name, "preflight", folder,
            status="preparation_and_smoke", protocol="smoke traces and fixed code receipts; formal records indexed separately",
            artifacts=present(folder / "manifest.json", folder / "READINESS.md", folder / "smoke"))


def info_final_validation():
    # Append this after the search events so previous search evidence IDs remain stable.
    for base in sorted(EX.glob("local-kernel-information-astra-medium-20261104*")):
        for f in sorted((base / "final-validation").glob("*/*/*/result.json")):
            rep, route, run_dir = f.parent.name, f.parents[1].name, f.parents[2].name
            rid = "INFO/" + run_dir
            if rid not in RUNS:
                continue
            s = load(base / "runs" / run_dir / "selection.json", {})
            sha = s.get("agent_selected_sha256") if route == "agent_selected" else (s.get("best_search_measured") or {}).get("source_sha256")
            d = load(f, {})
            if d:
                perf(RUNS[rid], f, "/", d, event_id=f"{route}/{rep}", phase="final",
                     score=d.get("speedup"), score_kind="baseline/candidate speedup",
                     source_sha=sha, selection_route=route)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wsl-snapshot", type=Path, default=OUT / "wsl_snapshot.json")
    args = parser.parse_args()
    for indexer in (justgoal, info_study, shape_harness, atrex_trials, atrex_remote, atrex_local, kernelbench, misc):
        indexer()
    snapshot = load(args.wsl_snapshot, {})
    for run in snapshot.get("runs", []):
        if run["run_id"] in RUNS:
            raise ValueError(f"Duplicate WSL run: {run['run_id']}")
        RUNS[run["run_id"]] = run
    EVENTS.extend(snapshot.get("events", []))
    ISSUES.extend(snapshot.get("issues", []))
    info_final_validation()
    counts = collections.defaultdict(collections.Counter)
    for i, row in enumerate(EVENTS, 1):
        row["index_id"] = i
        counts[row["run_id"]][row["kind"]] += 1
        if row["kind"] == "measurement" and row.get("phase") == "search" and number(row.get("score")) is not None and row.get("all_pass") is True:
            counts[row["run_id"]]["eligible_search_score"] += 1
    for k, row in RUNS.items():
        row["counts"] = dict(counts[k])
    write_jsonl(OUT / "runs.jsonl", (finite_json(row) for row in RUNS.values()))
    write_jsonl(OUT / "events.jsonl", (finite_json(row) for row in EVENTS))
    write_jsonl(OUT / "index_issues.jsonl", ISSUES)
    with (OUT / "runs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ("run_id", "campaign", "tier", "task", "harness", "model", "effort", "hardware", "status", "stop",
                  "measurements", "eligible_search_scores", "tool_calls", "active_s", "queue_s", "source")
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in RUNS.values():
            c = row["counts"]
            writer.writerow(dict(row, measurements=c.get("measurement", 0),
                                 eligible_search_scores=c.get("eligible_search_score", 0), tool_calls=c.get("tool_call", 0)))
    print(f"{len(RUNS)} runs/catalog records, {len(EVENTS)} events, {len(ISSUES)} parse issues")


if __name__ == "__main__":
    main()
