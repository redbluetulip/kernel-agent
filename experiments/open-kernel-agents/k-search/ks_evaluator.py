"""Keep the trusted evaluation transport and its lock alive across controller loss."""

from __future__ import annotations

import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time

from ks_tasks import _trusted_import


class GuardedCommandEvaluator:
    """One private guardian per invocation, with cancellable queue accounting."""

    def __init__(self, transport_file, config, shapes):
        self.request = {'transport_file': str(transport_file), 'config': config, 'shapes': list(shapes)}
        self._state_lock = threading.Lock()
        self._execution_lock = threading.Lock()
        self._guardian = None
        self._cancelled = False
        self._queue_total = 0.0
        self._current_queue_total = 0.0
        self._queued_at = None

    def queue_seconds(self):
        with self._state_lock:
            ongoing = 0 if self._queued_at is None else time.monotonic() - self._queued_at
            return self._queue_total + self._current_queue_total + ongoing

    def cancel(self):
        with self._state_lock:
            self._cancelled = True
            if self._guardian is not None:
                self._guardian.stdin.close()

    def reset_cancelled(self):
        if not self._execution_lock.acquire(blocking=False):
            raise RuntimeError('Cannot reset cancellation while evaluation is running')
        try:
            with self._state_lock:
                self._cancelled = False
        finally:
            self._execution_lock.release()

    def evaluate(self, source_dir, record_dir, *, phase='search'):
        return self._invoke(source_dir, record_dir, 'evaluate', {'phase': phase})

    def check(self, source_dir, record_dir, shape_id, workload=None):
        return self._invoke(source_dir, record_dir, 'check', {'shape_id': shape_id, 'workload': workload})

    def profile(self, source_dir, record_dir, shape_id):
        return self._invoke(source_dir, record_dir, 'profile', {'shape_id': shape_id})

    def _invoke(self, source_dir, record_dir, operation, parameters):
        if not self._execution_lock.acquire(blocking=False):
            raise RuntimeError('One evaluation at a time per evaluator guardian')
        guardian = None
        try:
            record_dir = Path(record_dir).absolute()
            if record_dir.is_symlink() or not record_dir.is_dir():
                raise ValueError('Evaluation guardian requires a fresh real record directory')
            # The frozen transport must inspect the original path for symlinks before resolving it.
            request = dict(self.request, source_dir=str(Path(source_dir).absolute()), record_dir=str(record_dir),
                           operation=operation, parameters=parameters)
            with self._state_lock:
                if self._cancelled:
                    return _failure('Evaluation cancelled before guardian startup', 0)
                with (record_dir / 'guardian.log').open('xb') as log:
                    # The trusted evaluator needs the WSL toolchain, never model credentials.
                    names = ('PATH', 'HOME', 'TMPDIR', 'LD_LIBRARY_PATH', 'WSL_DISTRO_NAME',
                             'CUDA_HOME', 'CUDA_VISIBLE_DEVICES', 'LANG', 'LC_ALL', 'PYTHONUTF8')
                    environment = {name: os.environ[name] for name in names if name in os.environ}
                    guardian = subprocess.Popen([sys.executable, '-B', __file__], stdin=subprocess.PIPE,
                                                stdout=subprocess.PIPE, stderr=log, start_new_session=True,
                                                text=True, encoding='utf-8', env=environment)
                self._guardian = guardian
                guardian.stdin.write(json.dumps(request, ensure_ascii=False, allow_nan=False) + '\n')
                guardian.stdin.flush()

            error = 'Evaluator guardian exited without a result'
            for line in guardian.stdout:
                event = json.loads(line)
                if event['type'] == 'queue':
                    with self._state_lock:
                        self._current_queue_total = event['total']
                        self._queued_at = event['started']
                if event['type'] == 'done':
                    error = event['error']
            if error is None and guardian.wait() == 0:
                with (record_dir / 'normalized.json').open(encoding='utf-8') as stream:
                    return json.load(stream)
            with self._state_lock:
                return _failure(error or 'Evaluator guardian failed', self._current_queue_total)
        finally:
            if guardian is not None:
                with self._state_lock:
                    guardian.stdin.close()
                    self._guardian = None
                guardian.stdout.close()
                guardian.wait()
            with self._state_lock:
                self._queue_total += self._current_queue_total
                self._current_queue_total = 0.0
                self._queued_at = None
            self._execution_lock.release()


def _failure(reason, queue_seconds):
    return {'status': 'error', 'all_pass': False, 'latencies_us': {}, 'raw_result': {},
            'queue_seconds': queue_seconds, 'gpu_seconds': 0.0, 'error': reason}


def _send(event):
    try:
        print(json.dumps(event, allow_nan=False), flush=True)
        return True
    except BrokenPipeError:
        return False


def _guardian_main():
    request = json.loads(sys.stdin.readline())
    transport = _trusted_import('_ksearch_justgoal_transport', request['transport_file'])
    evaluator = transport.CommandEvaluator(request['config'], request['shapes'])
    action = {'evaluate': evaluator.evaluate, 'profile': evaluator.profile, 'check': evaluator.check}[request['operation']]
    outcome = {'error': 'Trusted evaluation did not finish'}

    def run():
        try:
            record = Path(request['record_dir'])
            result = action(Path(request['source_dir']), record, **request['parameters'])
            outcome['error'] = (None if (record / 'normalized.json').is_file() else
                                result.get('error') or 'Trusted transport produced no normalized result')
        except Exception as exc:
            outcome['error'] = f'{type(exc).__name__}: {exc}'

    job = threading.Thread(target=run, name='trusted-evaluator')
    job.start()
    control = sys.stdin.fileno()
    previous = None
    pipe_open = True
    try:
        while job.is_alive():
            # The pinned transport holds both values under one lock, and monotonic time
            # has the same origin in the controller and guardian on HISTORICAL_WSL.
            with evaluator._state_lock:
                state = (evaluator._queue_total, evaluator._queued_at)
            if state != previous:
                pipe_open = _send({'type': 'queue', 'total': state[0], 'started': state[1]})
                if not pipe_open:
                    break
            previous = state
            if select.select([control], [], [], 0.025)[0]:
                # The controller closes its side of the pipe on cancellation or death.
                break
    finally:
        evaluator.cancel()
        job.join()
    # Cancellation can finish with useful normalized evidence and an exact queue total.
    if pipe_open and _send({'type': 'queue', 'total': evaluator.queue_seconds(), 'started': None}):
        _send({'type': 'done', **outcome})


if __name__ == '__main__':
    _guardian_main()
