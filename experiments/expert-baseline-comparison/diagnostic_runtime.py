"""Derive the new batch evaluator from the hash-pinned original runtime."""


def replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Evaluator release no longer matches diagnostic patch: {before!r}")
    return source.replace(before, after)


def derive(name, original):
    if name not in ("justgoal_worker.py", "justgoal_evaluator_strict.py"):
        return original
    source = original.decode("utf-8").replace("\r\n", "\n")
    if name == "justgoal_worker.py":
        source = replace(source, "def __init__(self, message, *, kind):",
                         'def __init__(self, message, *, kind, stage="runtime"):')
        source = replace(source, "        self.kind = kind", "        self.kind = kind\n        self.stage = stage")
        source = replace(source, "[:4096], kind=kind)", '[:4096], kind=kind, stage=metadata.get("stage", "runtime"))')
        source = replace(source, "def _candidate_failure(error, torch):", """def _candidate_failure(error, torch, *, stage="runtime"):
    error_class = type(error)
    if error_class.__module__.startswith("triton.") and error_class.__name__ in {
        "CompilationError", "CompileTimeAssertionFailure", "PTXASError", "OutOfResources",
    }:
        stage = "compilation"
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    summary = f"{error_class.__name__}: {lines[-1] if lines else 'no message'}"[:400]""")
        source = replace(source, '"error": f"{type(error).__name__}: {error}"[:4096]}\n\n\ndef _serve_workloads',
                         '"stage": stage, "error": summary}\n\n\ndef _serve_workloads')
        source = replace(source, "load_failure = _candidate_failure(error, torch)",
                         'load_failure = _candidate_failure(error, torch, stage="entry")')
    else:
        source = replace(source, 'result["checks"].append({"seed": seed, "all_pass": False, "reason": error.kind})',
                         '''result["checks"].append({"seed": seed, "all_pass": False, "reason": error.kind,
                                     "failure_stage": error.stage, "error_summary": str(error)[:400]})''')
        source = replace(source, '            result["status"] = "incorrect"\n            return result',
                         '''            result["status"] = "incorrect"
            if verdict.get("reason") == "unexpected output count":
                verdict.update(failure_stage="entry", error_summary="Unexpected output container or count")
            elif not verdict["inputs_unchanged"]:
                verdict.update(failure_stage="runtime", error_summary="Candidate modified a frozen input")
            else:
                verdict.update(failure_stage="comparison", error_summary="Output failed shape, dtype or numerical comparison")
            return result''')
        source = replace(source, '''        except WorkloadCandidateError as error:
            result["status"] = error.kind
            return result
        latency''', '''        except WorkloadCandidateError as error:
            result.update(status=error.kind, failure_stage=error.stage, error_summary=str(error)[:400])
            return result
        latency''')
    return source.encode("utf-8")


def stage(original_directory, output, expected):
    import hashlib

    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, frozen in sorted(expected.items()):
        original = (original_directory / name).read_bytes()
        if hashlib.sha256(original).hexdigest() != frozen:
            raise ValueError(f"Original evaluator digest differs for {name}")
        data = derive(name, original)
        (output / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes
