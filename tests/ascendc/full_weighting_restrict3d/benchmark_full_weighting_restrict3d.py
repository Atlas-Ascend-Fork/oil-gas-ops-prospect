# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License").
"""NPU Event timing for the full public interface."""
import csv
import math
import statistics
from pathlib import Path

import torch


def load_baselines(op):
    with Path(__file__).with_name("H100_BASELINE.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    baselines = {int(r["case_id"]): float(r["event_median_us"]) for r in rows}
    if (len(rows) != 20 or set(baselines) != set(range(1, 21)) or
            any(r["operator"] != op for r in rows) or
            not all(math.isfinite(v) and v > 0 for v in baselines.values())):
        raise ValueError("Invalid H100 baseline")

    return baselines


def _p90(samples: list[float]) -> float:
    ordered = sorted(samples)
    return ordered[max(0, int(len(ordered) * 0.9 + 0.999999) - 1)]


def _measure(function, args, kwargs, warmup: int, repeat: int) -> list[float]:
    for _ in range(warmup):
        function(*args, **kwargs)
    torch.npu.synchronize()
    samples = []
    # Resolve the stream outside the interval. Both events delimit one complete
    # API call and are read before reuse, including all output allocations.
    stream = torch.npu.current_stream()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    for _ in range(repeat):
        start.record(stream)
        function(*args, **kwargs)
        end.record(stream)
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return samples


def measure(function, args, kwargs, baseline):
    samples = _measure(function, args, kwargs, 10, 30)
    median = statistics.median(samples)
    ratio = baseline / median
    return dict(baseline_us=baseline, npu_median_us=median, npu_p90_us=_p90(samples),
                ratio=ratio, performance_passed=ratio >= 0.3, samples_us=samples)


if __name__ == "__main__":
    import sys
    from test_full_weighting_restrict3d import main
    sys.exit(main(["--mode", "perf", *sys.argv[1:]]))
