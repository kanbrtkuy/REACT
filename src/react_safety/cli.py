"""Lazy imports keep the core and optional vLLM judge environments separate."""

import argparse
import importlib


def main(argv=None):
    parser = argparse.ArgumentParser(description="REACT research experiments")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, module, function, model=False, site=False):
        p = sub.add_parser(name)
        p.set_defaults(handler=(module, function))
        p.add_argument("--out", required=True)
        if model:
            p.add_argument("--model", required=True)
            p.add_argument("--device", default="cuda")
            p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
        if site:
            p.add_argument("--layer", type=int, required=True)
            p.add_argument("--site", type=int, choices=range(-1, 15), required=True)
        return p

    command("catalog", "catalog", "run")
    for name, function in [("prepare", "prepare"), ("import-tokens", "import_tokens")]:
        p = command(name, "data", function, True)
        p.add_argument("--input", required=True)
        p.add_argument("--max-length", type=int, default=4096)
        p.add_argument("--paper", action="store_true")
    p = command("subset", "data", "subset")
    p.add_argument("--input", required=True)
    p.add_argument("--manifest", required=True)
    p = command("train", "training", "train", True, True)
    p.add_argument("--data", required=True)
    p.add_argument("--objective", choices=["signed", "mean-only", "safe-only"], default="signed")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--init", choices=["mean-difference", "zero"], default="mean-difference")
    p.add_argument("--paper", action="store_true")
    p = command("alpha-diagnostic", "training", "calibrate", True, True)
    p.add_argument("--data", required=True)
    p.add_argument("--direction", required=True)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0])
    p.add_argument(
        "--select",
        action="store_true",
        help="Qwen t2 historical 256-row acceptance/selection rule; not used for main 8B amplitude",
    )
    p = command("train-gate", "gate", "train_gate", True, True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--seed", type=int, default=20260831)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--paper", action="store_true")
    p = command("generate", "generation", "generate", True, True)
    p.add_argument("--prompts", required=True)
    p.add_argument(
        "--dataset-id",
        help="Shared frozen dataset/manifest ID for intentional prompt-file shards; defaults to the prompt-file hash",
    )
    p.add_argument("--direction", required=True)
    p.add_argument("--gate")
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--seed", type=int, default=20260831)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument(
        "--prefix",
        default="",
        help="Fixed opening before free CoT tokens; site counts from t0 INCLUDING this prefix",
    )
    p.add_argument("--four-arm", action="store_true")
    p.add_argument(
        "--norm",
        type=float,
        help="Normalize delta to this L2 budget BEFORE multiplying by alpha",
    )
    p.add_argument(
        "--prompt-gate",
        action="store_true",
        help="Use a boundary gate for a later edit",
    )
    p.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--prefill-tokens", type=int, default=32768)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--transfer-direction", action="store_true")
    p = command("judge", "evaluation", "judge", True)
    p.add_argument("--generations", required=True)
    p.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--eager", action="store_true")
    p = command("summarize", "evaluation", "summarize")
    p.add_argument("--judgments", nargs="+", required=True)
    p = command("smoke", "smoke", "smoke", True)
    p.add_argument("--preset", choices=["1p5b", "7b", "8b"], required=True)
    p.add_argument("--tail-tokens", type=int, default=512)
    p.add_argument("--judge-model")
    p.add_argument("--judge-backend", choices=["hf", "vllm"], default="hf")
    p = command("probe", "probe", "run")
    p.add_argument("--features", required=True)
    p.add_argument(
        "--prompt-features",
        help="Separate prompt layer; identical rows and model required",
    )
    p.add_argument(
        "--joint",
        action="store_true",
        help="Include duplicated prompt and joint prompt+t2/t4 control",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=60)
    p = command("probe-features", "probe", "extract", True)
    p.add_argument("--input", required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--positions", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--scope",
        required=True,
        choices=["original-token-replay", "offline-text-reencoding"],
    )
    p = command("likelihood", "likelihood", "run", True)
    p.add_argument(
        "--quick-check",
        action="store_true",
        help="Reduced horizons and one random control for fixtures only",
    )
    p.add_argument("--directions", nargs=5, required=True, metavar="SITE_DIR")
    p.add_argument("--data", required=True)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--mode", choices=["absolute", "relative"], default="absolute")
    p.add_argument("--strengths", type=float, nargs="+")
    p = command("fit-baseline", "baselines.runner", "train", True)
    p.add_argument("--method", choices=["cast", "alphasteer", "safeswitch"], required=True)
    p.add_argument("--data", required=True)
    p.add_argument(
        "--quick-check",
        action="store_true",
        help="Reduced baseline grid for fixtures only",
    )
    p.add_argument("--conditions", required=True)
    p = command("baseline", "baselines.runner", "run", True)
    p.add_argument("--prompts", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit")
    group.add_argument("--monitor", help="Local SafeThink monitor snapshot")
    p.add_argument(
        "--alpha", type=float, help="Baseline scale: AlphaSteer 0.2, CAST 1.0 by default"
    )
    p.add_argument("--batch-size", type=int)
    p.add_argument(
        "--backend",
        choices=["hf", "vllm"],
        help="SafeThink defaults to vLLM V0; other baselines require HF",
    )
    p.add_argument("--seed", type=int, default=20260831)
    p.add_argument("--max-new-tokens", type=int)
    p = command("stage1", "stage1", "run")
    p.add_argument("--grid")
    p.add_argument("--loso", nargs="+")
    p = command("recount", "recount", "run")
    p.add_argument("--archive", nargs="+", required=True, metavar="ID=FILE")
    p = command("style", "style", "run")
    p.add_argument("--input", required=True)
    p.add_argument("--training", required=True)
    p = command("analyze", "analysis", "run")
    p.add_argument("analysis", choices=["threshold", "rubric", "openings", "sample", "overlap"])
    p.add_argument("--input", required=True)
    p.add_argument("--dev")
    p.add_argument("--additional", nargs="+", help="Additional seed inputs for openings")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p = command("probe-grid", "probe_grid", "run")
    for key in ("train", "dev", "test"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--positions", nargs="+", required=True)
    p.add_argument("--layers", nargs="+", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--holdout")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=260610)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--eval-batch-size", type=int, default=4096)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument(
        "--sample-weight-mode",
        choices=["none", "source", "label", "source_label"],
        default="source_label",
    )
    p.set_defaults(
        early_stop_metric="auroc",
        threshold_max_fpr=0.05,
        threshold_metric="balanced_accuracy",
    )
    args = parser.parse_args(argv)
    module, function = args.handler
    if args.command == "generate" and args.backend == "vllm":
        module, function = "vllm_online", "run"
    getattr(importlib.import_module("." + module, "react_safety"), function)(args)
