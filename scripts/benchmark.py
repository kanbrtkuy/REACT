"""A/B microbenchmark using two installed source trees and one shared CUDA model."""

import argparse
import importlib.util
import statistics
import sys
import time
from pathlib import Path

import torch
from react_safety import generation, models
from react_safety.io import digest, require, write_json
from react_safety.training import direction


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["baseline-src", "model", "direction", "out"]:
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=6)
    a = ap.parse_args()
    require(
        a.batch > 0 and a.tokens > 0 and a.repeats >= 2 and not Path(a.out).exists(),
        "Invalid benchmark",
    )
    path = Path(a.baseline_src) / "react_safety"
    spec = importlib.util.spec_from_file_location(
        "prior_react", path / "__init__.py", submodule_search_locations=[str(path)]
    )
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    from prior_react import generation as previous

    require(previous.branch is not generation.branch, "Not comparing distinct sources")
    m, t = models.load(a.model)
    delta, _ = direction(a.direction, a.model, a.layer, 2)
    delta = delta.cuda()
    prompts = [
        models.prompt_ids(t, f"Compute {i + 1} plus three and show the arithmetic.")
        for i in range(a.batch)
    ]
    seeds = [20260831 + i for i in range(a.batch)]

    def measure(api):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        prefix, states = api.native_prefix(m, t, prompts, seeds, 3)
        rows = api.branch(
            m, t, prompts, prefix, states, layer=a.layer, delta=delta, max_new_tokens=a.tokens
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        n = sum(len(r["tail_ids"]) + len(r["prefix_ids"]) for r in rows)
        return dict(
            seconds=elapsed,
            tokens=n,
            tokens_per_second=n / elapsed,
            peak_allocated=torch.cuda.max_memory_allocated(),
            ids_sha256=digest([(r["prefix_ids"], r["tail_ids"]) for r in rows]),
        )

    samples = {"previous": [], "release": []}
    versions = [("previous", previous), ("release", generation)]
    for i in range(-1, a.repeats):
        pair = {
            label: measure(api) for label, api in (versions if i % 2 == 0 else reversed(versions))
        }
        require(pair["previous"]["ids_sha256"] == pair["release"]["ids_sha256"], "Token regression")
        if i >= 0:
            for label, result in pair.items():
                samples[label].append(result)
    med = {
        k: statistics.median(r["tokens_per_second"] for r in rows) for k, rows in samples.items()
    }
    peaks = {k: max(r["peak_allocated"] for r in rows) for k, rows in samples.items()}
    result = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        layer=a.layer,
        batch=a.batch,
        max_tokens=a.tokens,
        measured_pairs=a.repeats,
        identical_ids=True,
        median_tps=med,
        percent_change=100 * (med["release"] / med["previous"] - 1),
        max_allocated=peaks,
    )
    write_json(Path(a.out), dict(**result, samples=samples))
    print(result, flush=True)


if __name__ == "__main__":
    run()
