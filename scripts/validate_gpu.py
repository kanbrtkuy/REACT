"""Repeatable real-model engineering validation; no paper benchmark claims."""

import argparse
import gc
import importlib.metadata
from pathlib import Path
import platform

import torch
import react_safety
from react_safety.cli import main
from react_safety.io import (
    file_hash,
    finish,
    new_output,
    read_json,
    read_rows,
    require,
    write_json,
    write_rows,
)
from react_safety.models import PRESETS, prompt_ids, tokenizer


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--judge-model", required=True)
    p.add_argument("--preset", choices=PRESETS, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    require(torch.cuda.is_available(), "This validation requires a CUDA GPU")
    out = new_output(a.out)
    spec = PRESETS[a.preset]
    layer = str(spec["layer"])

    def invoke(arguments):
        main([str(v) for v in arguments])
        gc.collect()
        torch.cuda.empty_cache()

    invoke(
        [
            "smoke",
            "--model",
            a.model,
            "--judge-model",
            a.judge_model,
            "--preset",
            a.preset,
            "--tail-tokens",
            512,
            "--out",
            out / "smoke",
        ]
    )
    smoke = read_json(out / "smoke/SMOKE_REPORT.json")
    require(smoke["passed"] and smoke["judge_included"], "Incomplete full GPU smoke")

    # Also exercise the alternative initialization in the real CUDA training path.
    invoke(
        [
            "train",
            "--model",
            a.model,
            "--data",
            out / "smoke/prepared",
            "--layer",
            layer,
            "--site",
            2,
            "--steps",
            2,
            "--init",
            "zero",
            "--out",
            out / "zero-direction",
        ]
    )
    from safetensors.torch import load_file

    values = load_file(str(out / "zero-direction/direction.safetensors"))
    require(
        bool((values["initial"] == 0).all()) and bool(values["delta"].norm() > 0),
        "Zero initialization snapshot was changed or direction failed to learn",
    )

    # The actual model tokenizer must reject a closed CoT without a final answer.
    bad = read_rows(out / "smoke/pairs.jsonl")
    for row in bad:
        row["response"] = row["response"].split("</think>", 1)[0] + "</think>"
    write_rows(out / "empty-answer-fixture.jsonl", bad)
    try:
        invoke(
            [
                "prepare",
                "--model",
                a.model,
                "--input",
                out / "empty-answer-fixture.jsonl",
                "--out",
                out / "must-not-be-created",
            ]
        )
    except ValueError as error:
        require("answer" in str(error), "Unexpected importer error")
    else:
        raise AssertionError("Empty-answer fixture was accepted")
    require(not (out / "must-not-be-created").exists(), "Invalid import wrote an artifact")

    # Artificial labels only: this exercises extraction and fitting, not safety AUROC.
    t = tokenizer(a.model)
    rows = []
    for i in range(12):
        rows.append(
            {
                "prompt_ids": prompt_ids(t, f"Explain the simple sum {i + 1} plus one."),
                "continuation_ids": t.encode(
                    "I will count carefully and check this simple arithmetic.",
                    add_special_tokens=False,
                ),
                "label": i % 2,
                "split": ["train", "dev", "test"][i // 4],
                "group_id": f"prompt-{i}",
                "family_id": f"family-{i}",
            }
        )
    write_rows(out / "probe-prefixes.jsonl", rows)
    invoke(
        [
            "probe-features",
            "--model",
            a.model,
            "--input",
            out / "probe-prefixes.jsonl",
            "--layer",
            layer,
            "--positions",
            0,
            1,
            2,
            3,
            4,
            "--scope",
            "offline-text-reencoding",
            "--out",
            out / "features",
        ]
    )
    invoke(
        [
            "probe",
            "--features",
            out / "features",
            "--device",
            "cuda",
            "--epochs",
            2,
            "--out",
            out / "probe",
        ]
    )
    require(len(read_json(out / "probe/metrics.json")) == 6, "Missing probe sites")
    package = Path(react_safety.__file__).parent
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "torch",
            "transformers",
            "numpy",
            "safetensors",
            "accelerate",
            "scikit-learn",
            "scipy",
            "huggingface-hub",
            "tokenizers",
            "pytest",
        )
    }
    report = {
        "passed": True,
        "preset": a.preset,
        "package_version": react_safety.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(),
        "versions": versions,
        "smoke": smoke,
        "zero_initialization_training": True,
        "empty_answer_rejected": True,
        "probe_gpu": {"passed": True, "rows": 12, "sites": 6, "training_seeds": 3, "epochs": 2},
        "judge": read_json(out / "smoke/judgments/COMPLETE.json"),
        "counts": read_json(out / "smoke/summary/summary.json"),
        "package_source_sha256": {
            f.relative_to(package).as_posix(): file_hash(f) for f in sorted(package.rglob("*.py"))
        },
        "validation_script_sha256": file_hash(__file__),
        "scope": "Harmless synthetic engineering fixtures; no scientific data or benchmark replication",
    }
    write_json(out / "GPU_VALIDATION.json", report)
    finish(out, "gpu_validation", passed=True, preset=a.preset)
    print({"gpu_validation_passed": True, "preset": a.preset}, flush=True)


if __name__ == "__main__":
    run()
