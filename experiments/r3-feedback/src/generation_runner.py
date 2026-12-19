import os
import time
from pathlib import Path

from .checkpoint_manager import load_prepared
from .config import matrix, software_hash
from .environment import gpu_environment, mock_environment
from .experiment_logger import atomic_text, digest, file_hash, lock, now, read_json, write_json
from .feedback_builder import build_messages
from .harness_adapter import MockProvider, RealProvider, api_parameters, extract_code
from .selection_fidelity import bind_output, cached_eval


def prerequisite(cfg, prepared, selection, mock):
    manifest = load_prepared(cfg, prepared)
    report = read_json(selection)
    if report["synthetic"] != mock or report["manifest"] != manifest["manifest_hash"]:
        raise ValueError("selection mode/manifest mismatch")
    parent_path = Path(prepared) / ("mock_parents" if mock else "real_parents") / "parents.json"
    parents = read_json(parent_path)
    env = mock_environment() if mock else gpu_environment()
    for name, artifact in (("selection", report), ("parents", parents)):
        if artifact["synthetic"] != mock or artifact["manifest"] != manifest["manifest_hash"]:
            raise ValueError(f"{name} mode/manifest mismatch")
        if not artifact["passed"]:
            raise ValueError(f"{name} prerequisite not met; no formal pilot is allowed")
        if artifact["environment"]["fingerprint"] != env["fingerprint"]:
            raise ValueError(f"{name} hardware/environment differs")
    return manifest, parents, env, parent_path


def cost_estimate(raw, model):
    usage = raw.get("response", {}).get("usage") or {}
    price = model["pricing_per_million"]
    if price.get("input") is None or price.get("output") is None:
        return None
    if "prompt_tokens" not in usage or "completion_tokens" not in usage:
        return None
    return (usage["prompt_tokens"]*price["input"] + usage["completion_tokens"]*price["output"])/1e6


def save_state(directory, state, status, **fields):
    state.update(status=status, updated_at=now(), **fields)
    write_json(directory / "state.json", state)


def generate_one(cfg, unit, directory, messages, parent_code, mock, ledger, ledger_path,
                 cap, retry_uncertain=False, retry_rejected=False, provider=None):
    """At most one accepted response; ambiguous transport failures require explicit retry."""
    directory = Path(directory)
    state_path, raw_path = directory / "state.json", directory / "raw_response.json"
    state = read_json(state_path) if state_path.exists() else dict(unit, status="prepared", attempts=0)
    params = api_parameters(cfg["model"], messages, unit["seed"])
    prompt_hash = digest(messages)
    if state.get("prompt_hash", prompt_hash) != prompt_hash:
        raise ValueError("Frozen prompt changed")
    state["prompt_hash"] = prompt_hash
    state["requested_model"] = cfg["model"]["model"]
    state["seed_reproducibility"] = "best_effort_not_guaranteed" if cfg["model"]["seed_supported"] else "API_seed_not_sent_schedule_seed_only"
    write_json(directory / "input.json", {"messages": messages, "params": params, "prompt_hash": prompt_hash})
    if not raw_path.exists():
        old_status = state["status"]
        if old_status in ("request_started", "api_uncertain"):
            if not retry_uncertain:
                save_state(directory, state, "api_uncertain", reason="request may have been accepted; explicit --retry-uncertain required")
                return state
            state["possible_duplicate_remote_generation"] = True
        if old_status == "api_rejected" and not retry_rejected:
            return state
        if old_status in ("generated", "complete", "candidate_failure", "evaluating", "infrastructure_failure"):
            raise ValueError(f"Missing persisted raw response for {unit['id']}; refusing to regenerate")
        used_retries = 0
        while True:
            if not mock and len(ledger["attempts"]) >= cap:
                save_state(directory, state, "budget_exhausted")
                return state
            if provider is None:
                provider = MockProvider(parent_code) if mock else RealProvider(cfg)
            attempt = {"unit": unit["id"], "at": now(), "number": state["attempts"]+1, "outcome": "started"}
            if not mock:
                ledger["attempts"].append(attempt)
                write_json(ledger_path, ledger)
            state["attempts"] += 1
            save_state(directory, state, "request_started", request_started_at=now())
            start = time.monotonic()
            try:
                raw = provider.generate(params)
                # Save complete raw response before parsing. If interrupted after this point, never call API again.
                raw["request_wall_seconds"] = time.monotonic()-start
                write_json(raw_path, raw)
                attempt["outcome"] = "response_saved"
                if not mock:
                    write_json(ledger_path, ledger)
                break
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                # Never persist exception strings: upstream messages can embed credentials/URLs.
                fields = {"error_class": type(exc).__name__, "http_status": status,
                          "request_wall_seconds": time.monotonic()-start}
                if status == 429:
                    attempt["outcome"] = "rate_limited"
                    save_state(directory, state, "rate_limited", **fields)
                elif status is not None and 400 <= status < 500 and status not in (408, 409):
                    attempt["outcome"] = "rejected"
                    save_state(directory, state, "api_rejected", **fields)
                else:
                    attempt["outcome"] = "uncertain"
                    save_state(directory, state, "api_uncertain", **fields)
                if not mock:
                    write_json(ledger_path, ledger)
                if status == 429 and used_retries < cfg["model"]["retry_limit"]:
                    time.sleep(min(30, cfg["model"]["retry_backoff_seconds"]*2**used_retries))
                    used_retries += 1
                    continue
                return state
    raw = read_json(raw_path)
    if bool(raw.get("synthetic", False)) != mock:
        raise ValueError("Raw response mode mismatch")
    raw_hash = file_hash(raw_path)
    if state.get("raw_response_sha256", raw_hash) != raw_hash:
        raise ValueError("Raw response changed on disk")
    response = raw.get("response", {})
    save_state(directory, state, "response_saved", raw_response_sha256=raw_hash,
               returned_model=response.get("model"), system_fingerprint=response.get("system_fingerprint"),
               response_id=response.get("id"), token_usage=response.get("usage"),
               estimated_api_cost=cost_estimate(raw, cfg["model"]), provider_reported_cost=None,
               request_wall_seconds=raw.get("request_wall_seconds"))
    try:
        code = extract_code(raw)
        atomic_text(directory / "candidate.py", code)
        save_state(directory, state, "generated", generated_code_sha256=file_hash(directory / "candidate.py"))
    except (ValueError, SyntaxError, KeyError, TypeError) as exc:
        save_state(directory, state, "candidate_failure", failure="response_parse_or_contract", correctness=False,
                   error_class=type(exc).__name__)
    return state


def run_pilot(cfg, prepared, selection, output, mock=False, max_units=None, cap=None,
              retry_uncertain=False, retry_rejected=False, generate_only=False):
    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    manifest, parents, env, parent_path = prerequisite(cfg, prepared, selection, mock)
    plan = matrix(cfg)
    cap = cfg["experiment"]["max_api_calls"] if cap is None else cap
    if cap < 0 or (max_units is not None and max_units < 0):
        raise ValueError("Budget limits cannot be negative")
    binding = {"manifest": manifest["manifest_hash"], "software_hash": software_hash(),
               "model": cfg["model"], "selection_report_sha256": file_hash(selection),
               "parent_report_sha256": file_hash(parent_path), "environment": env,
               "synthetic": mock, "plan": plan, "workload_hash": digest(cfg["tasks"])}
    with lock(output / ".runner.lock"):
        bind_output(output, binding)
        write_json(output / "frozen_selection_report.json", read_json(selection))
        write_json(output / "frozen_parent_report.json", parents)
        write_json(output / "config_snapshot.json", {"experiment": cfg["experiment"], "tasks": cfg["tasks"], "model": cfg["model"]})
        for task_id, record in manifest["tasks"].items():
            for cp, parent in record["checkpoints"].items():
                saved_parent = output / "parents" / f"{task_id}__{cp}.py"
                if saved_parent.exists() and file_hash(saved_parent) != parent["sha256"]:
                    raise ValueError("Frozen parent copy changed")
                if not saved_parent.exists():
                    atomic_text(saved_parent, (prepared / parent["path"]).read_text(encoding="utf-8"))
        ledger_path = output / "api_ledger.json"
        ledger = read_json(ledger_path) if ledger_path.exists() else {"attempts": [], "budget_changes": []}
        ledger["budget_changes"].append({"at": now(), "max_api_calls": cap})
        write_json(ledger_path, ledger)
        processed = 0
        for unit in plan:
            directory = output / "units" / unit["id"]
            state_path = directory / "state.json"
            state = read_json(state_path) if state_path.exists() else None
            if state and state["status"] == "generated" and generate_only:
                continue
            if state and state["status"] in ("complete", "candidate_failure"):
                if state.get("generated_code_sha256") and file_hash(directory / "candidate.py") != state["generated_code_sha256"]:
                    raise ValueError("Completed candidate code changed")
                continue
            if max_units is not None and processed >= max_units:
                break
            task_id, cp = unit["task"], unit["checkpoint"]
            parent = manifest["tasks"][task_id]["checkpoints"][cp]
            parent_path_code = prepared / parent["path"]
            parent_code = parent_path_code.read_text(encoding="utf-8")
            measurements = parents["parents"][task_id + "/" + cp]
            hardware = {k: env[k] for k in ("gpu_name", "compute_capability")}
            messages = build_messages(task_id, cfg["tasks"][task_id], parent_code, unit["condition"], measurements, hardware)
            # A saved generated/evaluating/infra state resumes evaluation with identical code.
            if not state or state["status"] not in ("generated", "evaluating", "infrastructure_failure"):
                state = generate_one(cfg, unit, directory, messages, parent_code, mock, ledger, ledger_path,
                                     cap, retry_uncertain, retry_rejected)
            else:
                if state["prompt_hash"] != digest(messages):
                    raise ValueError("Resume prompt mismatch")
                if file_hash(directory / "candidate.py") != state["generated_code_sha256"]:
                    raise ValueError("Resume code mismatch")
            state.update(parent_code_sha256=parent["sha256"], workload_hash=digest(cfg["tasks"][task_id]), synthetic=mock)
            write_json(state_path, state)
            if state["status"] in ("generated", "evaluating", "infrastructure_failure") and not generate_only:
                save_state(directory, state, "evaluating")
                result = cached_eval(cfg, task_id, directory / "candidate.py", parent_path_code,
                                     directory / "evaluation", mock, env, seed=unit["seed"])
                save_state(directory, state, "complete" if result["status"] == "success" else result["status"],
                           correctness=result.get("correctness"), failure=result.get("failure"),
                           evaluation_sha256=file_hash(directory / "evaluation/evaluation.json"))
            print(f"{unit['id']}: {state['status']}", flush=True)
            processed += 1
        statuses = {}
        for unit in plan:
            path = output / "units" / unit["id"] / "state.json"
            status = read_json(path)["status"] if path.exists() else "pending"
            statuses[status] = statuses.get(status, 0) + 1
        report = {"synthetic": mock, "planned_units": len(plan), "api_attempts": len(ledger["attempts"]), "statuses": statuses}
        write_json(output / "run_status.json", report)
        return report


def evaluate_saved(cfg, prepared, output, mock=False):
    """Separate recovery entry: never constructs an LLM provider."""
    output, prepared = Path(output), Path(prepared)
    manifest = load_prepared(cfg, prepared)
    binding = read_json(output / "binding.json")
    env = mock_environment() if mock else gpu_environment()
    if binding["synthetic"] != mock or binding["manifest"] != manifest["manifest_hash"] or binding["environment"] != env:
        raise ValueError("Saved evaluation binding mismatch")
    with lock(output / ".runner.lock"):
        for unit in binding["plan"]:
            directory = output / "units" / unit["id"]
            if not (directory / "state.json").exists():
                continue
            state = read_json(directory / "state.json")
            if state["status"] not in ("generated", "evaluating", "infrastructure_failure"):
                continue
            if file_hash(directory / "candidate.py") != state["generated_code_sha256"]:
                raise ValueError("Saved code changed")
            parent = prepared / manifest["tasks"][unit["task"]]["checkpoints"][unit["checkpoint"]]["path"]
            result = cached_eval(cfg, unit["task"], directory / "candidate.py", parent,
                                 directory / "evaluation", mock, env, seed=unit["seed"])
            save_state(directory, state, "complete" if result["status"] == "success" else result["status"],
                       correctness=result.get("correctness"), failure=result.get("failure"),
                       evaluation_sha256=file_hash(directory / "evaluation/evaluation.json"))
