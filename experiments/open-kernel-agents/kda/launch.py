"""Run envelope for the KDA workflow. Default action is a model-free plan."""
from __future__ import annotations
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")


import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import uuid


ROOT = Path(__file__).resolve().parent
WINDOWS_TREE = Path('/path/to/project')
WSL_ROOT = Path('/path/to/runtime/experiments/open-kernel-agents/kda')
FYP_WSL_ROOT = WSL_ROOT.parent.parent / 'expert-baseline-comparison/kda'
OPERATORS = ('dsa_decode_fwd', 'gdn_fwd', 'moe_fp8_fwd')
SHARED_LOCK = Path('/path/to/runtime/experiments/local-justgoal-fixed-eval-20261103/gpu.lock')
SHARED = ROOT.parents[2] if (ROOT.parents[2] / 'experiment-tools').is_dir() else WINDOWS_TREE
sys.path.insert(0, str(SHARED / 'experiment-tools'))

from shape_harness.bridge import EvaluationBridge
from shape_harness.feedback import public_profile_csv
from shape_harness.storage import (CODE_EXTENSIONS, RUNTIME_EXTENSIONS, RunLock,
                                   atomic_json, bundle_hash, canonical_hash, read_json, snapshot)


class ActiveClock:
    def __init__(self, state, evaluator):
        self.elapsed = state['active_seconds']
        self.queued = state['queue_seconds']
        self.evaluator = evaluator
        self.started = time.monotonic()

    def measure(self):
        queue = self.evaluator.queue_seconds()
        return self.elapsed + max(0, time.monotonic() - self.started - queue), self.queued + queue


def capture(source, target):
    # The model can still write while the request is pending. Anchor directory
    # traversal and never dereference a candidate-supplied symlink or hardlink.
    root_fd = os.open(source, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            temporary = Path(temporary)
            total = 0
            entries = 0
            for directory, names, files, fd in os.fwalk('.', dir_fd=root_fd):
                entries += len(names) + len(files)
                if entries > 1024 or len(Path(directory).parts) > 32:
                    raise ValueError('Candidate source tree exceeds traversal limits')
                for name in names + files:
                    if stat.S_ISLNK(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                        raise ValueError('Candidate symlinks are prohibited')
                if '__pycache__' in names:
                    names.remove('__pycache__')
                for name in files:
                    if Path(name).suffix.lower() not in CODE_EXTENSIONS | RUNTIME_EXTENSIONS:
                        continue
                    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                    with os.fdopen(os.open(name, flags, dir_fd=fd), 'rb') as stream:
                        info = os.fstat(stream.fileno())
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                            raise ValueError('Candidate contains linked or special files')
                        data = stream.read(10 * 1024**2 + 1)
                    total += len(data)
                    if len(data) > 10 * 1024**2 or total > 32 * 1024**2:
                        raise ValueError('Candidate source bundle exceeds size limits')
                    path = temporary / directory / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
            return snapshot(temporary, target, implementation_only=True)
    finally:
        os.close(root_fd)


class Measurements:
    def __init__(self, root, task, evaluator, clock, limit, *, require_plan=False):
        self.root = root
        self.task = task
        self.evaluator = evaluator
        self.clock = clock
        self.limit = limit
        self.require_plan = require_plan

    def search(self, operation, shape=None, workload=None):
        if self.clock.measure()[0] >= self.limit:
            return {'status': 'timeout', 'all_pass': False, 'error': 'active_time_cap'}, None
        if self.require_plan:
            state = self.root / 'driver-state/workflow.json'
            turns = read_json(state)['turns'] if state.is_file() else []
            if [turn['phase'] for turn in turns[:2]] != ['draft', 'plan']:
                return {'status': 'error', 'all_pass': False, 'error': 'kda_plan_required'}, None
        if shape is not None and (shape not in self.task['workloads'] or
                                  workload is not None and workload not in self.task['workloads'][shape]):
            return {'status': 'error', 'all_pass': False, 'error': 'outside_frozen_workloads'}, None
        ident = uuid.uuid4().hex
        record = self.root / 'measurements' / ident
        record.mkdir(parents=True)
        try:
            manifest = capture(self.root / 'workspace/candidate', record / 'source')
        except (OSError, ValueError) as error:
            atomic_json(record / 'capture-error.json', {'error': str(error)})
            return {'status': 'error', 'all_pass': False, 'error': 'invalid_candidate_bundle'}, None
        atomic_json(record / 'source.json', manifest)
        source = record / 'source'
        if operation == 'profile':
            result = self.evaluator.profile(source, record, shape)
        elif operation == 'check':
            result = self.evaluator.check(source, record, shape, workload)
        else:
            result = self.evaluator.evaluate(source, record, phase='search')
        finished, _ = self.clock.measure()
        public = self.verdict(result, operation, shape)
        digest = manifest['sha256']
        public.update(evaluation_id=ident, source_sha256=digest, active_seconds=finished,
                      queue_seconds=result['queue_seconds'], gpu_seconds=result['gpu_seconds'])
        if finished >= self.limit:
            public.update(status='timeout', all_pass=False, error='active_time_cap')
        elif operation == 'evaluate' and public['all_pass']:
            public['candidate_id'] = 'c-' + digest
        if not public['all_pass']:
            public.pop('latencies_us', None)
        atomic_json(record / 'verdict.json', {'operation': operation, **public})
        csv = None
        if operation == 'profile' and public['status'] != 'timeout':
            public['profile_status'] = result.get('profile_status', 'collection_failed')
            if public['profile_status'] == 'collected':
                csv = public_profile_csv(record / 'profile.csv')
        return public, csv

    def verdict(self, result, operation, shape=None, *, phase='search'):
        all_pass = result.get('status') == 'ok' and result.get('all_pass') is True
        public = {'status': result['status'], 'all_pass': all_pass}
        if result.get('error'):
            public['error'] = 'trusted_evaluator_failed'
        if operation == 'evaluate' and all_pass:
            public.update(latencies_us=result['latencies_us'], log_score=result['log_score'])
        if phase == 'search':
            feedback = self.evaluator.public_feedback(result, mode=operation,
                                                       selection=None if shape is None else [shape])
            diagnostics = feedback['diagnostics']
            diagnostics.pop('gpu_telemetry', None)
            public['diagnostics'] = diagnostics
        return public

    def select(self):
        eligible = [read_json(path) for path in sorted(self.root.glob('measurements/*/verdict.json'))]
        eligible = [item for item in eligible if 'candidate_id' in item]
        if not eligible:
            return None
        selected = max(eligible, key=lambda row: (row['log_score'], -row['active_seconds']))
        self.selected_source(selected)
        atomic_json(self.root / 'selection.json', selected)
        return selected

    def selected_source(self, selected):
        source = self.root / 'measurements' / selected['evaluation_id'] / 'source'
        if bundle_hash(source) != selected['source_sha256']:
            raise RuntimeError('Archived source does not match the frozen selection')
        return source


def prepare_workspace(root, task_id, task, resume):
    work = root / 'workspace'
    if resume and work.is_dir():
        history = root / 'attempts' / uuid.uuid4().hex
        history.mkdir(parents=True)
        for name in ('evaluate.py', '.harness-ipc'):
            old = work / name
            if old.exists() or old.is_symlink():
                old.rename(history / name)
    if not (root / 'driver-state/workflow.json').is_file():
        (work / 'candidate').mkdir(parents=True, exist_ok=resume)
        if not (work / 'task.json').exists():
            atomic_json(work / 'task.json', task)
        if not (work / 'toolchain.md').exists():
            shutil.copyfile(SHARED / 'experiments/shape-harness-vs-serial/toolchain-reference.md',
                            work / 'toolchain.md')
    protected = (work, work / 'task.json', work / 'toolchain.md', work / 'candidate')
    if (any(path.is_symlink() for path in protected) or read_json(work / 'task.json') != task or
            not (work / 'toolchain.md').is_file() or not (work / 'candidate').is_dir()):
        raise RuntimeError(f'{task_id} task or candidate workspace changed')
    return work


@contextmanager
def worker_slot():
    directory = ROOT / 'runs/.worker-slots'
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for number in range(1, 4):
            handle = stack.enter_context((directory / f'{number}.lock').open('ab'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield number
            return
        raise RuntimeError('All three KDA worker slots are in use')


def stop_process(process):
    # Kill the group even if its leader already exited while leaving children.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=3)


def search(root, state, task, evaluator, plan, driver, resume):
    clock = ActiveClock(state, evaluator)
    service = Measurements(root, task, evaluator, clock, plan['active_seconds'],
                           require_plan=plan.get('require_kda_plan', False))
    runtime = root / 'driver-state'
    bridge = None
    process = None
    state.update(status='search_running', attempt=state['attempt'] + 1)
    atomic_json(root / 'state.json', state)
    try:
        work = prepare_workspace(root, plan['task'], task, resume)
        runtime.mkdir(exist_ok=True)
        bridge = EvaluationBridge(work, lambda: service.search('evaluate')[0], time_only=True,
                                  check=lambda s, w: service.search('check', s, w)[0],
                                  profile=lambda s: service.search('profile', s))
        bridge.start()
        command = [sys.executable, '-B', str(driver), '--workspace', str(work), '--runtime', str(runtime),
                   '--auth-home', plan['auth_home']]
        if 'release_sha256' in plan:
            command.extend(('--model', plan['model'], '--effort', plan['effort']))
        if resume and (runtime / 'workflow.json').is_file():
            command.append('--resume')
        with (root / f'driver-{state["attempt"]}.log').open('xb') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            checkpoint = 0.0
            while True:
                state['active_seconds'], state['queue_seconds'] = clock.measure()
                if (root / 'stop.request').exists():
                    state['status'] = 'paused'
                    break
                if state['active_seconds'] >= plan['active_seconds']:
                    state.update(status='deadline_reached', stop_reason='active_time_cap')
                    break
                code = process.poll()
                if code is not None or bridge.last_error is not None:
                    workflow = runtime / 'workflow.json'
                    stop = read_json(workflow).get('stop_reason') if code == 0 and not bridge.last_error and workflow.is_file() else None
                    if stop == 'budget_closeout':
                        state.update(status='budget_closeout', stop_reason=stop)
                    elif stop == 'unresolved_implementation_blocker':
                        state.update(status='implementation_blocked', stop_reason=stop)
                    else:
                        state.update(status='driver_failed', driver_returncode=code, stop_reason='driver_or_bridge_failure')
                    break
                now = time.monotonic()
                if now - checkpoint >= 1:
                    atomic_json(root / 'state.json', state)
                    atomic_json(work / 'search-budget.json', {'active_seconds': state['active_seconds'],
                                'remaining_effective_seconds': max(0, plan['active_seconds'] - state['active_seconds'])})
                    checkpoint = now
                time.sleep(0.05)
    except KeyboardInterrupt:
        state['status'] = 'paused'
    except BaseException:
        state['status'] = 'driver_failed'
        raise
    finally:
        if bridge is not None:
            bridge.stop_accepting()
        try:
            evaluator.cancel()
            if process is not None:
                stop_process(process)
            if bridge is not None:
                bridge.close(timeout=30)
        finally:
            atomic_json(root / 'state.json', state)
    if state['status'] in {'deadline_reached', 'budget_closeout'}:
        selected = service.select()
        state['status'] = 'awaiting_validation' if selected else 'no_valid_candidate'
        atomic_json(root / 'state.json', state)
    return state


def validate(root, state, task, evaluator, plan):
    service = Measurements(root, task, evaluator, None, None)
    selected = read_json(root / 'selection.json')
    source = service.selected_source(selected)
    state['status'] = 'validating'
    atomic_json(root / 'state.json', state)
    results = []
    try:
        for index in range(1, plan['validation_repetitions'] + 1):
            if (root / 'stop.request').exists():
                break
            group = root / 'validation' / str(index)
            summary = group / 'verdict.json'
            if not summary.exists():
                record = group / uuid.uuid4().hex
                atomic_json(record / 'source.json', {'source_sha256': selected['source_sha256']})
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(evaluator.evaluate, source, record, phase='final')
                    try:
                        while True:
                            if (root / 'stop.request').exists():
                                evaluator.cancel()
                                break
                            try:
                                result = future.result(timeout=0.1)
                                break
                            except FutureTimeout:
                                continue
                    except KeyboardInterrupt:
                        evaluator.cancel()
                        raise
                if (root / 'stop.request').exists():
                    break
                verdict = service.verdict(result, 'evaluate', phase='final')
                verdict.update(source_sha256=selected['source_sha256'], record=record.name,
                               queue_seconds=result['queue_seconds'], gpu_seconds=result['gpu_seconds'])
                atomic_json(summary, verdict)
            results.append(read_json(summary))
    except KeyboardInterrupt:
        pass
    finally:
        complete = len(results) == plan['validation_repetitions']
        passed = complete and all(item['all_pass'] for item in results)
        state['status'] = ('complete' if passed else 'validation_failed') if complete else 'validation_paused'
        atomic_json(root / 'final.json', {'source_sha256': selected['source_sha256'],
                    'results': results, 'all_final_repetitions_pass': passed,
                    'final_geomean_speedup': math.exp(sum(r['log_score'] for r in results) / len(results)) if passed else None})
        atomic_json(root / 'state.json', state)
    return state


def plan_for(task_id, run_id, release_path=None):
    release = read_json(release_path) if release_path else None
    project = FYP_WSL_ROOT if release else ROOT
    settings = {'model': release['model'], 'effort': release['effort']} if release else {
        'model': 'gpt-6-astra', 'effort': 'medium'}
    return {'task': task_id, 'run': run_id, **settings,
            'mode': 'time_only', 'active_seconds': release['active_seconds'] if release else 7200, 'search_seeds': [0, 1, 2],
            'final_seeds': [101, 102, 103], 'validation_repetitions': 3,
            'shared_gpu_lock': str(SHARED_LOCK), 'gpu_wait_excluded': True, 'max_workers': 3,
            'require_kda_plan': True,
            'initial_candidates': [], 'run_dir': str(project / 'runs' / task_id / run_id),
            'workflow_driver': str(project / 'workflow/driver.py'),
            'auth_home': str((WSL_ROOT if release else ROOT) / 'auth'),
            'task_config': str(project / 'configs' / (task_id + '.json')),
            **({'release_sha256': hashlib.sha256(release_path.read_bytes()).hexdigest(),
                'evaluator_runtime': str(release_path.parent / 'evaluator-runtime')} if release else {})}


def verify_release(release_path=None):
    from evaluator_adapter import verify_trusted_inputs

    gate = read_json(ROOT / 'workflow/verified.json')
    if gate.get('formal_ready') is not True:
        raise RuntimeError('Workflow gate is closed. See READINESS.md for required evidence.')
    receipt_path = ROOT / gate['model_receipt']
    if not receipt_path.resolve().is_relative_to(ROOT / 'smoke') or receipt_path.is_symlink():
        raise RuntimeError('Model receipt must be a trusted local smoke artifact')
    receipt = read_json(receipt_path)
    ready = (receipt.get('status'), receipt.get('model'), receipt.get('provider'), receipt.get('effort'))
    if (ready != ('passed', 'gpt-6-astra', 'openai', 'medium') or
            receipt.get('tool_return_verified') is not True or
            receipt.get('implementation_profile_enforced') is not True or
            receipt.get('credential_file_not_openable_by_tool') is not True or
            receipt.get('evaluation_ipc_roundtrip') != 'synthetic_cpu_only' or
            hashlib.sha256(receipt_path.read_bytes()).hexdigest() != gate['model_receipt_sha256']):
        raise RuntimeError('Required authenticated model and tool evidence is missing or changed')
    manifest = read_json(ROOT / 'manifest.json')
    release = read_json(release_path) if release_path else None
    if release:
        replacements = release['kda_file_sha256']
        if set(replacements) != {'launch.py', 'workflow/driver.py', 'evaluator_adapter.py'}:
            raise RuntimeError('Unexpected FYP KDA release file set')
        manifest['file_sha256'].update(replacements)
    files = {ROOT / name: value for name, value in manifest['file_sha256'].items()}
    files.update({Path(name): value for name, value in manifest['external_runtime_sha256'].items()})
    for file, expected in files.items():
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Pinned deployment or runtime input changed: {file}')
    for name, expected in gate['gpu_receipts_sha256'].items():
        path = ROOT / name
        result = read_json(path)
        if result.get('status') != 'ok' or result.get('all_pass') is not True or (
                hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            raise RuntimeError(f'Fixed-code GPU smoke evidence is missing or changed: {name}')
    subprocess.run([sys.executable, '-B', str(ROOT / 'prepare_native.py'), '--check'], check=True)
    transport_release = None
    if release:
        transport = '/path/to/project/experiment-tools/shape_harness/evaluation.py'
        transport_release = {transport: release['tooling_sha256'][transport]}
    trusted = verify_trusted_inputs(transport_release=transport_release)
    formal_evaluator_sha256 = trusted['formal_evaluator_sha256']
    if not formal_evaluator_sha256 or any(trusted['sha256'].get(name) != digest
                                          for name, digest in formal_evaluator_sha256.items()):
        raise RuntimeError('Formal evaluator fingerprints differ from verified runtime inputs')
    if release:
        runtime = release_path.parent / 'evaluator-runtime'
        expected = release['experiment']['trusted_evaluator_files_sha256']
        if set(expected) != {Path(name).name for name in formal_evaluator_sha256}:
            raise RuntimeError('Unexpected FYP evaluator release file set')
        formal_evaluator_sha256 = {str(runtime / name): value for name, value in expected.items()}
        for file, digest in formal_evaluator_sha256.items():
            if hashlib.sha256(Path(file).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f'FYP evaluator file changed: {file}')
    return gate, formal_evaluator_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'verify', 'run', 'status', 'stop', 'validate'), nargs='?', default='plan')
    parser.add_argument('--task', required=True, choices=OPERATORS)
    parser.add_argument('--run-id', default='r1', choices=('r1', 'r2', 'r3', 'fyp31-6h'))
    parser.add_argument('--fyp-release', type=Path)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if bool(args.fyp_release) != (args.run_id == 'fyp31-6h'):
        parser.error('The FYP release applies only to fyp31-6h')
    release_path = args.fyp_release.resolve() if args.fyp_release else None
    required_root = FYP_WSL_ROOT if release_path else WSL_ROOT
    plan = plan_for(args.task, args.run_id, release_path)
    if release_path and plan['active_seconds'] != 21600:
        parser.error('FYP 3.1 requires 21,600 effective seconds')
    if args.action == 'plan':
        print(json.dumps(plan, indent=2))
        return
    if args.action == 'verify':
        if ROOT != required_root or os.environ.get('WSL_DISTRO_NAME') != 'HISTORICAL_WSL':
            parser.error('Verify the deployed copy inside HISTORICAL_WSL')
        verify_release(release_path)
        print(json.dumps({'status': 'preparation_verified', 'task': args.task, 'model_requests': 0,
                          'gpu_requests': 0, 'formal_runs_started': 0}))
        return
    root = Path(plan['run_dir'])
    path = root / 'state.json'
    if args.action == 'status':
        print(json.dumps(read_json(path) if path.is_file() else {'status': 'not_started'}))
        return
    if args.action == 'stop':
        if not path.is_file() or read_json(path)['status'] not in {'search_running', 'validating'}:
            parser.error('No active run to stop')
        (root / 'stop.request').touch()
        return
    if not args.launch:
        parser.error('Explicit --launch is required for live work')
    if ROOT != required_root or os.environ.get('WSL_DISTRO_NAME') != 'HISTORICAL_WSL':
        parser.error('Run the deployed copy inside HISTORICAL_WSL')
    driver = Path(plan['workflow_driver'])
    try:
        gate, formal_evaluator_sha256 = verify_release(release_path)
    except (OSError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    from evaluator_adapter import build_evaluator, load_task

    task_config = load_task(args.task)
    task = task_config['task']
    if release_path:
        task['description'] = task['description'].replace('two effective hours', 'six effective hours')
    contract = canonical_hash({'plan': plan, 'task_config': task_config, 'workflow': gate,
                               'formal_evaluator_sha256': formal_evaluator_sha256})
    with RunLock(root / 'supervisor.lock'), worker_slot() as slot:
        state = read_json(path) if path.exists() else {
            'status': 'new', 'active_seconds': 0.0, 'queue_seconds': 0.0, 'attempt': 0, 'contract': contract}
        status = state['status']
        if state['contract'] != contract:
            parser.error('Run contract changed')
        if status in {'complete', 'no_valid_candidate', 'validation_failed', 'implementation_blocked'} or (
                args.action == 'run' and status == 'awaiting_validation'):
            print(json.dumps({**state, 'skipped': True}))
            return
        if status in {'search_running', 'validating', 'deadline_reached', 'budget_closeout'}:
            parser.error('Unclean stop needs explicit evidence reconciliation before resuming')
        if status in {'paused', 'driver_failed', 'validation_paused'} and not args.resume:
            parser.error('Partial run requires --resume')
        if args.action == 'validate' and status not in {'awaiting_validation', 'validation_paused'}:
            parser.error('Complete and freeze search before validation')
        if args.action == 'run' and status not in {'new', 'paused', 'driver_failed'}:
            parser.error('Use validate for the frozen selection')
        if args.resume and status in {'new', 'awaiting_validation'}:
            parser.error('No stopped attempt to resume')
        if args.resume:
            (root / 'stop.request').unlink(missing_ok=True)
        evaluator = build_evaluator(args.task, root, runtime=Path(plan['evaluator_runtime']) if release_path else None)
        state.update(worker_slot=slot, pid=os.getpid(), scheduling='up_to_three_sessions_one_global_gpu_lock')

        def terminate(_signal, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, terminate)
        if args.action == 'validate':
            print(json.dumps(validate(root, state, task, evaluator, plan)))
        else:
            print(json.dumps(search(root, state, task, evaluator, plan, driver, args.resume)))


if __name__ == '__main__':
    main()
