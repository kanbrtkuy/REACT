"""Validate serialized artifacts through the same commands used by replicators."""

import argparse
from pathlib import Path

import torch
from react_safety.cli import main
from react_safety.io import finish, new_output, read_json, read_rows, require, verify
from react_safety.models import resident_models
from react_safety.smoke import fixtures


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "judge-model", "core", "extended", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    require(torch.cuda.is_available(), "CUDA required")
    root = new_output(a.out)
    fixtures(root, varied_openings=True)
    checks = []

    def call(name, command, *opts):
        dest = root / name
        model = [] if command == "probe" else ["--model", a.model]
        main(list(map(str, [command, *model, *opts, "--out", dest])))
        verify(dest)
        checks.append(name)
        print("PASS", name, flush=True)
        return dest

    data = call("prepared", "prepare", "--input", root / "pairs.jsonl")
    gate = call(
        "gate",
        "train-gate",
        "--layer",
        20,
        "--site",
        2,
        "--prompts",
        root / "gate.jsonl",
    )
    require(
        0 <= read_json(gate / "metrics.json")["dev_auroc"] <= 1,
        "Invalid development AUROC",
    )
    f = call(
        "prompt17",
        "probe-features",
        "--input",
        a.core / "probe-prefixes.jsonl",
        "--layer",
        17,
        "--scope",
        "offline-text-reencoding",
    )
    probe = call(
        "joint",
        "probe",
        "--features",
        a.core / "features",
        "--prompt-features",
        f,
        "--joint",
        "--epochs",
        2,
        "--device",
        "cuda",
    )
    require(
        set(read_json(probe / "conditional.json")) == {"joint_t2", "joint_t4"},
        "Missing joint readout",
    )
    for mode, strength in (("absolute", 1), ("relative", 0.01)):
        folder = call(
            mode,
            "likelihood",
            "--quick-check",
            "--reference",
            "--data",
            data,
            "--directions",
            *[a.extended / f"site-{i}" for i in range(5)],
            "--mode",
            mode,
            "--strengths",
            strength,
        )
        require(read_rows(folder / "measurements.jsonl"), "Missing likelihood results")
    for method in ("cast", "alphasteer", "safeswitch", "safethink"):
        if method == "safethink":
            flags = ["--monitor", a.judge_model, "--backend", "hf"]
        else:
            saved = call(
                method + "-fit",
                "fit-baseline",
                "--data",
                data,
                "--conditions",
                root / "gate.jsonl",
                "--method",
                method,
                "--quick-check",
            )
            flags = ["--fit", saved]
        folder = call(
            method,
            "baseline",
            *flags,
            "--prompts",
            root / "prompts.jsonl",
            "--max-new-tokens",
            16,
        )
        rows = read_rows(folder / "generations.jsonl")
        require(
            len(rows) == 4 and {r["arm"] for r in rows} == {"p0", method},
            "Missing baseline rows",
        )
    finish(
        root,
        "cli_validation",
        passed=checks,
        scope="harmless engineering fixtures, reduced grids; baseline paths: primary HF only",
    )
    print("PASS all CLI checks", flush=True)


if __name__ == "__main__":
    with resident_models():
        run()
