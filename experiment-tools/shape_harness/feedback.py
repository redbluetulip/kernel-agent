"""Project search feedback without exposing private evaluator records."""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from uuid import UUID


_MAX_WORKLOAD_DIAGNOSTICS = 512


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _public_checks(source_checks, seeds, outputs, *, workload=False):
    checks = []
    tested = set()
    for check in source_checks if isinstance(source_checks, list) else ():
        if not isinstance(check, dict):
            continue
        seed = check.get("seed")
        if type(seed) is not int or seed not in seeds or seed in tested:
            continue
        tested.add(seed)
        item = {"seed": seed, "all_pass": check.get("all_pass") is True}
        if type(check.get("inputs_unchanged")) is bool:
            item["inputs_unchanged"] = check["inputs_unchanged"]
        reason = check.get("reason")
        if (reason in ("Expected two output tensors", "output shape/dtype/device mismatch") or
                workload and reason in ("unexpected output count", "oom", "candidate_error")):
            item["reason"] = check["reason"]
        details = []
        source_outputs = check.get("outputs")
        if not isinstance(source_outputs, list):
            source_outputs = []
        for index, output in enumerate(source_outputs[:max(len(outputs), 2)]):
            if not isinstance(output, dict):
                continue
            detail = {key: output[key] for key in ("max_abs_error", "atol", "rtol")
                      if _finite(output.get(key))}
            nonfinite = output.get("nonfinite_max_abs_error")
            if nonfinite in ("NaN", "Infinity", "-Infinity"):
                detail.update(max_abs_error=None, nonfinite_max_abs_error=nonfinite)
            if index < len(outputs):
                detail["output"] = outputs[index]
            if workload and output.get("reason") in ("output shape/dtype/device mismatch", "nonfinite output"):
                detail["reason"] = output["reason"]
            detail["pass"] = output.get("pass") is True
            details.append(detail)
        item["outputs"] = details
        checks.append(item)
    return checks, tested


def _valid_workload_uuid(value):
    if not isinstance(value, str) or len(value) not in (32, 36):
        return False
    try:
        parsed = UUID(value)
    except ValueError:
        return False
    return value in (parsed.hex, str(parsed))


def _public_workloads(rows, seeds, outputs, remaining):
    workloads = {}
    for uuid, row in rows.items():
        if len(workloads) >= remaining:
            break
        if not _valid_workload_uuid(uuid) or not isinstance(row, dict):
            continue
        status = row.get("status")
        if status not in ("pass", "incorrect", "oom", "candidate_error"):
            continue
        checks, tested = _public_checks(row.get("checks"), seeds, outputs, workload=True)
        failed = [check for check in checks if not check["all_pass"]]
        item = {"status": status, "all_pass": row.get("all_pass") is True,
                "checked_seeds": [seed for seed in seeds if seed in tested],
                "failed_seeds": [check["seed"] for check in failed],
                "unchecked_seeds": [seed for seed in seeds if seed not in tested]}
        if failed:
            item["checks"] = failed
        for key in ("reference", "candidate"):
            timing = row.get(key)
            if isinstance(timing, dict) and _finite(timing.get("median_us")) and timing["median_us"] > 0:
                item[key] = {"median_us": timing["median_us"]}
        if _finite(row.get("speedup")) and row["speedup"] > 0:
            item["speedup"] = row["speedup"]
        workloads[uuid] = item
    return workloads


def evaluation_diagnostics(result, shapes, seeds, outputs):
    raw = result.get("raw_result", {})
    if not isinstance(raw, dict):
        raw = {}
    rows = raw.get("shapes", {})
    if not isinstance(rows, dict):
        rows = {}
    diagnostics = {"shapes": {}}
    workload_count = 0
    has_workloads = False
    profile_uuid = raw.get("profile_workload_uuid")
    for shape in shapes:
        row = rows.get(shape)
        if not isinstance(row, dict):
            continue
        checks, tested = _public_checks(row.get("checks"), seeds, outputs)
        public_row = {"all_pass": row.get("all_pass") is True, "checks": checks,
                      "unchecked_seeds": [seed for seed in seeds if seed not in tested]}
        if public_row["all_pass"]:
            for key in ("reference", "candidate"):
                timing = row.get(key, {})
                if isinstance(timing, dict) and _finite(timing.get("median_us")):
                    public_row[key] = {"median_us": timing["median_us"]}
                    samples = timing.get("samples_us")
                    if isinstance(samples, list) and len(samples) <= 100 and all(_finite(x) for x in samples):
                        public_row[key]["samples_us"] = samples
                    if timing.get("windows") == "A-B-B-A":
                        public_row[key]["windows"] = timing["windows"]
            if _finite(row.get("speedup")):
                public_row["paired_speedup"] = row["speedup"]
        if isinstance(row.get("workloads"), dict):
            has_workloads = True
            source_workloads = row["workloads"]
            workloads = _public_workloads(source_workloads, seeds, outputs,
                                          _MAX_WORKLOAD_DIAGNOSTICS - workload_count)
            public_row["workloads"] = workloads
            workload_count += len(workloads)
            if len(workloads) < len(source_workloads):
                public_row["omitted_workload_diagnostics"] = len(source_workloads) - len(workloads)
            if raw.get("mode") == "profile" and _valid_workload_uuid(profile_uuid) and profile_uuid in workloads:
                diagnostics["profile_workload_uuid"] = profile_uuid
        diagnostics["shapes"][shape] = public_row
    if _finite(raw.get("peak_allocated_mib")):
        diagnostics["evaluator_peak_cuda_allocated_mib"] = raw["peak_allocated_mib"]
    peak = raw.get("candidate_worker_peak_allocated_mib")
    if has_workloads and _finite(peak) and peak >= 0:
        diagnostics["candidate_peak_cuda_allocated_mib"] = peak
    telemetry = raw.get("gpu_telemetry")
    if isinstance(telemetry, dict):
        diagnostics["gpu_telemetry"] = {
            key: telemetry[key][:512] for key in ("columns", "before", "after")
            if isinstance(telemetry.get(key), str)
        }
    if type(result.get("returncode")) is int:
        diagnostics["returncode"] = result["returncode"]
    if isinstance(result.get("diagnostic"), str):
        diagnostics["execution_error"] = result["diagnostic"][-4096:]
    return diagnostics


def public_profile_csv(path: Path):
    """Keep metric cells and units, omit process and host metadata."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("NCU CSV did not produce a regular report file")
    with path.open("rb") as stream:
        data = stream.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("NCU CSV exceeds the public report size limit")
    output = io.StringIO()
    writer = csv.writer(output)
    has_metrics = False
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        header = next(reader, [])
        if not {"Kernel Name", "Metric Name", "Metric Unit", "Metric Value"} <= set(header):
            raise ValueError("NCU CSV is missing the metrics header")
        metric_columns = (header.index("Metric Name"), header.index("Metric Value"))
        last_metric_column = max(metric_columns)
        columns = [i for i, name in enumerate(header) if name not in {"Process ID", "Process Name", "Host Name"}]
        writer.writerow([header[i] for i in columns])
        for row in reader:
            if len(row) <= last_metric_column:
                continue
            # NCU may omit trailing empty rule and speedup fields from metric rows.
            writer.writerow([row[i] if i < len(row) else "" for i in columns])
            has_metrics = has_metrics or all(row[i].strip() for i in metric_columns)
    except csv.Error as error:
        raise ValueError(f"Invalid NCU CSV data: {error}") from error
    if not has_metrics:
        raise ValueError("NCU CSV has no metric rows")
    result = output.getvalue().encode("utf-8")
    if len(result) > 8 * 1024 * 1024:
        raise ValueError("Public NCU CSV exceeds the report size limit")
    return result
