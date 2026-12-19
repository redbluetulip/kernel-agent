"""Evaluator extensions used by the FYP 3.1 release."""
import time

from .evaluation import CommandEvaluator
from .feedback import evaluation_diagnostics as frozen_diagnostics


class _DeferredUnlock:
    def __init__(self, lock):
        self.open = lock.open
        self.try_acquire = lock.try_acquire
        self.deferred_at = None

    def close(self):
        self.deferred_at = time.monotonic()


class ProfileCommandEvaluator(CommandEvaluator):
    """Retain the shared lock through both phased NCU capture and its CSV import."""

    def _run_prepared(self, command, cwd, log, lock, ready, permit, result):
        if "profile_status" in result:
            self._profile_lock = _DeferredUnlock(lock)
            lock = self._profile_lock
        return super()._run_prepared(command, cwd, log, lock, ready, permit, result)

    def _finish_profile(self, result, shape_id, record_dir, import_command, cwd, deadline):
        try:
            super()._finish_profile(result, shape_id, record_dir, import_command, cwd, deadline)
        finally:
            if result["gpu_seconds"] and self._profile_lock.deferred_at is not None:
                result["gpu_seconds"] += time.monotonic() - self._profile_lock.deferred_at


def _detail(row):
    stage, summary = row.get("failure_stage"), row.get("error_summary")
    if stage not in ("entry", "compilation", "runtime", "comparison") or not isinstance(summary, str):
        return {}
    return {"failure_stage": stage, "error_summary": " ".join(summary.split())[:400]}


def evaluation_diagnostics(result, shapes, seeds, outputs):
    diagnostics = frozen_diagnostics(result, shapes, seeds, outputs)
    raw_result = result.get("raw_result")
    raw = raw_result.get("shapes", {}) if isinstance(raw_result, dict) else {}
    for shape, row in diagnostics["shapes"].items():
        for uuid, case in row.get("workloads", {}).items():
            source = raw[shape]["workloads"][uuid]
            case.update(_detail(source))
            raw_checks = {check["seed"]: check for check in source.get("checks", [])
                          if isinstance(check, dict) and type(check.get("seed")) is int}
            for check in case.get("checks", []):
                check.update(_detail(raw_checks.get(check["seed"], {})))
    return diagnostics
