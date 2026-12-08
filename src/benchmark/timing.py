"""Wall-clock latency measurement for one callable on one device."""

import time

import numpy as np
import torch


def synchronizer(device):
    """Return a function that waits for queued GPU work (no-op on CPU)."""
    if device.startswith("cuda"):
        return torch.cuda.synchronize
    return lambda: None


def latency_summary(seconds, batch_size):
    """Summarise per-call latencies (seconds) in milliseconds."""
    milliseconds = np.asarray(seconds) * 1e3
    median = float(np.median(milliseconds))
    return {
        "mean_ms": float(milliseconds.mean()),
        "std_ms": float(milliseconds.std()),
        "min_ms": float(milliseconds.min()),
        "median_ms": median,
        "p90_ms": float(np.percentile(milliseconds, 90)),
        "p95_ms": float(np.percentile(milliseconds, 95)),
        "p99_ms": float(np.percentile(milliseconds, 99)),
        "max_ms": float(milliseconds.max()),
        "per_sample_median_ms": median / batch_size,
        "throughput_samples_per_s": 1e3 * batch_size / median if median else None,
    }


def time_callable(function, device, warmup, repeats):
    """Time ``function`` after warm-up; return (first-call s, list of s).

    The first call is reported separately because it includes one-off costs
    such as CUDA context set-up, cuDNN algorithm selection, and allocator
    growth.
    """
    synchronize = synchronizer(device)
    synchronize()
    start = time.perf_counter()
    function()
    synchronize()
    first_call = time.perf_counter() - start
    for _ in range(warmup):
        function()
    synchronize()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        synchronize()
        timings.append(time.perf_counter() - start)
    return first_call, timings


def run_for_duration(function, device, minimum_seconds):
    """Call ``function`` repeatedly for at least ``minimum_seconds``.

    Returns (calls, elapsed seconds); used while sampling power.
    """
    synchronize = synchronizer(device)
    synchronize()
    calls = 0
    start = time.perf_counter()
    while True:
        function()
        calls += 1
        if calls % 10 == 0:
            synchronize()
            elapsed = time.perf_counter() - start
            if elapsed >= minimum_seconds:
                return calls, elapsed
