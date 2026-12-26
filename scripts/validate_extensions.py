"""CUDA checks for additional paper paths. Only synthetic arithmetic fixtures."""

import argparse
from pathlib import Path
import torch
from react_safety.cli import main
from react_safety.io import new_output, finish, require, verify, read_rows, write_json
from react_safety.smoke import fixtures


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", required=True, choices=["qwen3", "8b"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--judge-model")
    a = ap.parse_args()
    require(torch.cuda.is_available(), "CUDA required")
    root = new_output(a.out)
    fixtures(root, varied_openings=True)
    checks = []
    qwen = a.mode == "qwen3"
    layer = 22 if qwen else 20

    def call(name, *args, model=a.model):
        path = root / name
        main(list(map(str, [*args, *(["--model", model] if model else []), "--out", path])))
        verify(path)
        checks.append(name)
        print("PASS", name, flush=True)
        return path

    data = call("prepared", "prepare", "--input", root / "pairs.jsonl")

    def train(name, site=2, init="mean-difference", objective="signed", block=layer):
        return call(
            name,
            "train",
            "--data",
            data,
            "--site",
            site,
            "--init",
            init,
            "--layer",
            block,
            "--steps",
            2,
            "--objective",
            objective,
        )

    dirs = [
        train(f"site-{i}", site=i, init="zero" if qwen else "mean-difference") for i in range(5)
    ]

    def generate(name, site, direction, *opts, block=layer):
        path = call(
            name,
            "generate",
            "--direction",
            direction,
            "--site",
            site,
            "--layer",
            block,
            "--alpha",
            1,
            "--prompts",
            root / "prompts.jsonl",
            "--batch-size",
            2,
            "--max-new-tokens",
            24,
            "--norm",
            52.12837 if qwen else 11.21458,
            *opts,
        )
        result = read_rows(path / "generations.jsonl")
        require(len(result) == 2 * len(set(r["arm"] for r in result)), "Incomplete arms")
        for row in result:
            require(len(row["prefix_ids"]) == site + 1, "Prefix misalignment")
        return path, result

    if qwen:
        for i, d in enumerate(dirs):
            generate(f"qwen3-{i}", i, d)
    else:
        import gc
        from react_safety.models import load
        from react_safety import likelihood
        from react_safety.training import direction
        from react_safety.data import prepared

        for k in ("mean-only", "safe-only"):
            d = train(k, objective=k)
            generate(k + "-output", 2, d)
        boundary = train("boundary", -1, "zero")
        g = call(
            "prompt-gate",
            "train-gate",
            "--site",
            -1,
            "--layer",
            20,
            "--prompts",
            root / "gate.jsonl",
        )
        generate("boundary-output", -1, boundary, "--gate", g)
        generate("prompt-router", 2, dirs[2], "--gate", g, "--prompt-gate")
        for block in (9, 17, 25, 32):
            d = train("layer-" + str(block), block=block)
            generate("layer-output-" + str(block), 2, d, block=block)
        for site in range(9):
            generate(f"fixed-{site}", site, dirs[2], "--transfer-direction")
        for name, site, prefix in [
            ("first", 5, "First,"),
            ("initially", 5, "Initially,"),
            ("long", 9, "First, let me think."),
        ]:
            generate(name, site, dirs[2], "--prefix", prefix, "--transfer-direction")
        path, rows = generate("four", 2, dirs[2], "--four-arm")
        for rid in {r["id"] for r in rows}:
            by = {r["arm"]: r for r in rows if r["id"] == rid}
            require(
                len({r["prefix_sha256"] for r in by.values()}) == 1, "Unpaired mechanism prefixes"
            )
            for dst, src in [("token_only", "steering"), ("state_only", "p0")]:
                require(by[dst]["tail_ids"][0] == by[src]["tail_ids"][0], "Wrong token donor")
        # Short harmless trace: use the same measurement kernel, with reduced horizons.
        m, t = load(a.model)
        cfg = likelihood.config("absolute", [1.0], True)
        cfg.update(lags=[0, 1, 2], random_seeds=[202609140])
        inputs, _ = prepared(data, a.model)
        pool, chosen, _ = likelihood.cohort(inputs, cfg)
        units = likelihood.unit_directions(
            {i: direction(d, a.model, 20, i)[0] for i, d in enumerate(dirs)},
            cfg,
            m.config.hidden_size,
            "cuda",
        )
        backend = likelihood.HFBackend(m, 20)
        records = [
            r
            for e in chosen[:2]
            for r in likelihood.one_row(pool[e["source_index"]], e, backend, units, cfg)
        ]
        require(len(records) == 2 * len(likelihood.expected_keys(cfg)), "Incomplete measurements")
        checks.append("KL-NLL-zero-random-reference")
        del m, backend, units
        gc.collect()
        torch.cuda.empty_cache()
        if a.judge_model:
            verdicts = call(
                "four-judged",
                "judge",
                "--generations",
                path,
                "--batch-size",
                8,
                model=a.judge_model,
            )
            call("four-summary", "summarize", "--judgments", verdicts, model=None)
    write_json(
        root / "checks.json",
        dict(mode=a.mode, checks=checks, gpu=torch.cuda.get_device_name(), torch=torch.__version__),
    )
    finish(root, "extensions", passed=True, mode=a.mode)
    print("PASS", a.mode, len(checks), flush=True)


if __name__ == "__main__":
    from react_safety.models import resident_models

    with resident_models():
        run()
