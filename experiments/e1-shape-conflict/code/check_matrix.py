"""Recompute the archived discovery distances from median latencies, read-only."""
import json
from pathlib import Path

import numpy as np

from analyze import distance


def main():
    path = Path(__file__).resolve().parents[1] / "analysis" / "matrix.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    times = np.asarray(data["median_us"], dtype=float)
    expected = (len(data["candidates"]), len(data["shape_ids"]))
    if times.shape != expected or not np.all(np.isfinite(times) & (times > 0)):
        raise ValueError("Expected one positive finite median per candidate and shape")
    observed = distance(times)
    np.testing.assert_allclose(observed, data["shape_rank_distance"], atol=1e-12, rtol=0)
    print(f"{times.shape[0]} candidates, {times.shape[1]} shapes. Rank distances match.")


if __name__ == "__main__":
    main()
