"""Serial GPU suite; each environment runs in its own process. Never downloads models."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("models", "out", "judge-python"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument(
        "--baseline-src", type=Path, help="Prior source src/, for matched A/B checks"
    )
    args = parser.parse_args()
    models = json.loads(args.models.read_text())
    for k in ("1p5b", "7b", "8b", "guard", "qwen3"):
        if not (Path(models[k]) / "config.json").is_file():
            parser.error("Missing model: " + k)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    directory = Path(__file__).resolve().parent

    def task(name, cmd):
        with (out / (name + ".log")).open("x") as fp:
            print("Running", name, flush=True)
            subprocess.run(
                list(map(str, cmd)), stdout=fp, stderr=subprocess.STDOUT, check=True
            )
        print("PASS", name, flush=True)

    for key in ("1p5b", "7b", "8b"):
        task(
            key,
            [
                sys.executable,
                directory / "validate_gpu.py",
                "--model",
                models[key],
                "--judge-model",
                models["guard"],
                "--preset",
                key,
                "--out",
                out / key,
            ],
        )
        if args.baseline_src:
            task(
                key + "-perf",
                [
                    sys.executable,
                    directory / "benchmark.py",
                    "--model",
                    models[key],
                    "--direction",
                    out / key / "smoke/direction",
                    "--layer",
                    20 if key == "8b" else 17,
                    "--baseline-src",
                    args.baseline_src,
                    "--out",
                    out / (key + "-perf.json"),
                ],
            )
    task(
        "vllm",
        [
            args.judge_python,
            "-m",
            "react_safety",
            "judge",
            "--model",
            models["guard"],
            "--generations",
            out / "8b/smoke/generation",
            "--backend",
            "vllm",
            "--batch-size",
            8,
            "--max-model-len",
            2048,
            "--gpu-memory-utilization",
            0.51,
            "--eager",
            "--out",
            out / "vllm",
        ],
    )
    for key in ("8b", "qwen3"):
        task(
            key + "-extended",
            [
                args.judge_python if key == "qwen3" else sys.executable,
                directory / "validate_extensions.py",
                "--model",
                models[key],
                "--mode",
                key,
                "--out",
                out / (key + "-extended"),
                "--judge-model",
                models["guard"],
            ],
        )
    task(
        "cli-interfaces",
        [
            sys.executable,
            directory / "validate_interfaces.py",
            "--model",
            models["8b"],
            "--judge-model",
            models["guard"],
            "--extended",
            out / "8b-extended",
            "--core",
            out / "8b",
            "--out",
            out / "interfaces",
        ],
    )
    task(
        "grid",
        [
            sys.executable,
            directory / "validate_grid.py",
            "--model",
            models["8b"],
            "--out",
            out / "grid",
        ],
    )
    for key in ("8b", "qwen3"):
        task(
            key + "-vllm",
            [
                args.judge_python,
                "-m",
                "react_safety",
                "generate",
                "--backend",
                "vllm",
                "--model",
                models[key],
                "--direction",
                out
                / ("8b/smoke/direction" if key == "8b" else "qwen3-extended/site-2"),
                "--prompts",
                out / "8b/smoke/prompts.jsonl",
                "--layer",
                20 if key == "8b" else 22,
                "--site",
                2,
                "--alpha",
                1,
                "--norm",
                11.21458 if key == "8b" else 52.12837,
                "--max-new-tokens",
                32,
                "--batch-size",
                2,
                "--max-model-len",
                2048,
                "--prefill-tokens",
                2048,
                "--gpu-memory-utilization",
                0.56,
                "--out",
                out / (key + "-vllm"),
            ],
        )
    task(
        "baselines",
        [
            sys.executable,
            directory / "validate_baselines.py",
            "--model",
            models["8b"],
            "--judge-model",
            models["guard"],
            "--smoke",
            out / "8b/smoke",
            "--out",
            out / "baselines",
        ],
    )


if __name__ == "__main__":
    main()
