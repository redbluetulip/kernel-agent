"""Share exactly the same full-call wall timer across both GPU processes."""

import time


def measure(function, inputs, count, torch):
    for _ in range(3):
        function(**inputs)
    torch.cuda.synchronize()
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    samples = []
    for _ in range(count):
        flush.zero_()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        output = function(**inputs)
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1000)
        del output
    return samples


if __name__ == "__main__":
    import sys
    import justgoal_worker

    # Reuse the staging, snapshots and non-timing RPCs of the frozen workload worker.
    justgoal_worker._measure_candidate = measure
    justgoal_worker._serve_workloads(sys.argv[2], sys.argv[3])
