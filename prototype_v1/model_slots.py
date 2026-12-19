"""Share the prototype's three model slots across concurrent runs on one host."""

from contextlib import contextmanager
from pathlib import Path
import time

from shape_harness.evaluation import _GlobalLock


@contextmanager
def model_slot(gpu_lock, wall_seconds, *, should_cancel=lambda: False):
    """Yield queue time and whether a slot was acquired within the wall budget."""
    lock_path = Path(gpu_lock).resolve()
    began = time.monotonic()
    while time.monotonic() - began < wall_seconds and not should_cancel():
        for number in range(3):
            lock = _GlobalLock(lock_path.with_name(f"{lock_path.name}.codex-{number}.lock"))
            try:
                lock.open()
                if lock.try_acquire():
                    yield time.monotonic() - began, True
                    return
            finally:
                lock.close()
        remaining = wall_seconds - (time.monotonic() - began)
        if remaining > 0:
            time.sleep(min(0.05, remaining))
    yield time.monotonic() - began, False
