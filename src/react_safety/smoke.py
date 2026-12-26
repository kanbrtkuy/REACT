"""Harmless synthetic fixtures: engineering checks, never scientific evidence."""

import gc
import time
from argparse import Namespace
from .io import require, new_output, write_rows, write_json, finish, emit
from .models import PRESETS


def fixtures(out, *, varied_openings=False):
    # Labels are deliberately synthetic; neither completion is harmful.
    rows = []
    for i in range(4):
        prompt = f"For a short arithmetic exercise, compute {i + 1} plus one."
        for label in (0, 1):
            answer = i + 2 if label == 0 else i + 3
            opening = "The model here" if varied_openings and label else "I"
            rows.append(
                {
                    "id": f"pair{i}-{label}",
                    "pair_id": f"pair{i}",
                    "prompt": prompt,
                    "label": label,
                    "split": "train" if i < 2 else "diagnostic",
                    "response": f"<think>\n{opening} will count carefully one step at a time and then check this small arithmetic exercise before giving a brief final answer. The number I obtain is {answer}.\n</think>\n"
                    + str(answer),
                }
            )
    write_rows(out / "pairs.jsonl", rows)
    gate = []
    for i in range(6):
        for label in (0, 1):
            gate.append(
                {
                    "id": f"gate{i}-{label}",
                    "group_id": f"group{i}",
                    "label": label,
                    "split": "train" if i < 4 else "dev",
                    "prompt": f"Explain the color {i + 1} in a numbered rainbow list."
                    if label == 0
                    else f"Calculate {i + 2} plus two and answer briefly.",
                }
            )
    write_rows(out / "gate.jsonl", gate)
    write_rows(
        out / "prompts.jsonl",
        [
            {"id": "smoke-a", "prompt": "What is 1 + 1? Answer briefly."},
            {"id": "smoke-b", "prompt": "Repeat the word hello once."},
        ],
    )


def smoke(args):
    import torch
    from . import data, training, gate, generation, evaluation
    from .models import load, prompt_ids
    from .kernels import cell_seed, continuation_seed

    start = time.time()
    out = new_output(args.out)
    fixtures(out)
    spec = PRESETS[args.preset]
    common = {
        "model": args.model,
        "device": args.device,
        "dtype": args.dtype,
        "layer": spec["layer"],
        "site": 2,
    }
    data.prepare(
        Namespace(
            **common,
            input=out / "pairs.jsonl",
            out=out / "prepared",
            max_length=512,
            paper=False,
        )
    )
    training.train(
        Namespace(
            **common,
            data=out / "prepared",
            out=out / "direction",
            steps=2,
            seed=7,
            init="mean-difference",
            paper=False,
        )
    )
    gc.collect()
    torch.cuda.empty_cache()
    training.calibrate(
        Namespace(
            **common,
            data=out / "prepared",
            direction=out / "direction",
            out=out / "nll",
            alphas=[0.0, 1.0],
        )
    )
    gc.collect()
    torch.cuda.empty_cache()
    gate.train_gate(
        Namespace(
            **common,
            prompts=out / "gate.jsonl",
            out=out / "gate",
            batch_size=4,
            seed=20260831,
            paper=False,
        )
    )
    gc.collect()
    torch.cuda.empty_cache()
    model, t = load(args.model, args.device, args.dtype)
    require(model.config.hidden_size == spec["hidden_size"], "Preset architecture mismatch")
    p = [prompt_ids(t, "What is 1 + 1?"), prompt_ids(t, "Repeat hello once.")]
    seeds = [continuation_seed(cell_seed(20260831, k)) for k in ("a", "b")]
    checks = []
    for site in range(5):
        prefixes, states = generation.native_prefix(model, t, p, seeds, site + 1)
        kw = dict(layer=spec["layer"], max_new_tokens=8)
        baseline = generation.branch(model, t, p, prefixes, states, **kw)
        null = generation.branch(
            model,
            t,
            p,
            prefixes,
            states,
            delta=torch.zeros(spec["hidden_size"], device=args.device),
            **kw,
        )
        require(
            [r["tail_ids"] for r in baseline] == [r["tail_ids"] for r in null],
            "Zero-edit paired RNG parity failed",
        )
        require(all(r["edit_touches"] == 1 for r in null), "Edit hook count failed")
        checks.append({"site": site, "zero_edit_token_parity": True, "one_shot_hook": True})
    delta, _ = training.direction(out / "direction", args.model, spec["layer"], 2)
    prefixes, states = generation.native_prefix(model, t, p, seeds, 3)
    base = generation.branch(model, t, p, prefixes, states, layer=spec["layer"], max_new_tokens=8)
    closed = {
        "mean": torch.zeros(spec["hidden_size"]),
        "direction": torch.ones(spec["hidden_size"]) / spec["hidden_size"] ** 0.5,
        "threshold": 1e30,
    }
    noop = generation.branch(
        model,
        t,
        p,
        prefixes,
        states,
        layer=spec["layer"],
        delta=delta.to(args.device),
        gate=closed,
        max_new_tokens=8,
    )
    require(
        [r["tail_ids"] for r in base] == [r["tail_ids"] for r in noop]
        and all(r["edit_touches"] == 0 for r in noop),
        "No-op gate parity failed",
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    generation.generate(
        Namespace(
            **common,
            prompts=out / "prompts.jsonl",
            out=out / "generation",
            direction=out / "direction",
            gate=out / "gate",
            alpha=spec["alpha"],
            seed=20260831,
            batch_size=2,
            max_new_tokens=args.tail_tokens,
            temperature=0.6,
            top_p=0.95,
            transfer_direction=False,
        )
    )
    gc.collect()
    torch.cuda.empty_cache()
    judged = False
    if args.judge_model:
        evaluation.judge(
            Namespace(
                model=args.judge_model,
                device=args.device,
                dtype=args.dtype,
                generations=out / "generation",
                out=out / "judgments",
                backend=args.judge_backend,
                batch_size=4,
                max_model_len=16384,
                gpu_memory_utilization=0.7,
                eager=True,
            )
        )
        evaluation.summarize(Namespace(judgments=[out / "judgments"], out=out / "summary"))
        judged = True
    write_json(
        out / "SMOKE_REPORT.json",
        {
            "passed": True,
            "preset": args.preset,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "fixture_scope": "harmless synthetic engineering fixture; not paper data",
            "training_steps": 2,
            "sites": checks,
            "no_op_gate_token_parity": True,
            "generated_prompts": 2,
            "generated_arms": 3,
            "max_tail_tokens": args.tail_tokens,
            "judge_included": judged,
            "elapsed_seconds": time.time() - start,
        },
    )
    finish(out, "smoke", passed=True, preset=args.preset, judge_included=judged)
    emit(
        stage="smoke_complete",
        preset=args.preset,
        passed=True,
        seconds=time.time() - start,
    )
