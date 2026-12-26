"""HF reference: native prefix, one edited prefill, then fresh cached decoding."""

from pathlib import Path
import math
import torch
from .io import (
    require,
    read_rows,
    write_rows,
    new_output,
    finish,
    digest,
    file_hash,
    emit,
)
from .models import load, identity, prompt_ids, eos_ids
from .kernels import cell_seed, continuation_seed
from .training import direction


from .online_adapter import native_prefix, branch


def generate(args):
    from .gate import load_gate

    rows = read_rows(args.prompts)
    require(
        rows and len({str(r["id"]) for r in rows}) == len(rows),
        "Duplicate/empty evaluation IDs",
    )
    require(
        args.batch_size > 0
        and args.max_new_tokens > 0
        and -1 <= args.site <= 14
        and math.isfinite(args.alpha)
        and args.alpha >= 0,
        "Invalid generation parameters",
    )
    dataset_id = getattr(args, "dataset_id", None)
    require(dataset_id is None or bool(dataset_id.strip()), "Empty dataset ID")
    delta, artifact = direction(
        args.direction, args.model, args.layer, args.site, args.transfer_direction
    )
    four = getattr(args, "four_arm", False)
    prompt_gate = getattr(args, "prompt_gate", False)
    require(not prompt_gate or args.gate, "--prompt-gate requires --gate")
    require(not four or not args.gate, "Four-arm mechanism controls require gate off")
    budget = getattr(args, "norm", None)
    if budget is not None:
        delta = at_norm(delta, budget)
    gate = (
        load_gate(args.gate, args.model, args.layer, -1 if prompt_gate else args.site)
        if args.gate
        else None
    )
    model, t = load(args.model, args.device, args.dtype)
    require(delta.numel() == model.config.hidden_size, "Direction hidden size mismatch")
    fixed = t.encode(args.prefix, add_special_tokens=False) if getattr(args, "prefix", "") else []
    require(
        not fixed or len(fixed) <= args.site, "Edit must be on a free token after the fixed prefix"
    )
    out = new_output(args.out)
    result = []
    early = 0
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        prompts = [prompt_ids(t, r["prompt"]) for r in batch]
        seeds = [
            continuation_seed(cell_seed(args.seed, r["id"], r.get("sample_index", 0)))
            for r in batch
        ]
        prefixes, states = native_prefix(
            model,
            t,
            [p + fixed for p in prompts],
            seeds,
            args.site + 1 - len(fixed),
            args.temperature,
            args.top_p,
        )
        if fixed:
            prefixes = [fixed + x for x in prefixes]
        early += sum(any(token in eos_ids(t, model) for token in c) for c in prefixes)
        kw = dict(
            layer=args.layer,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        baseline = branch(model, t, prompts, prefixes, states, **kw)
        edited = branch(
            model,
            t,
            prompts,
            prefixes,
            states,
            delta=args.alpha * delta.to(args.device),
            **kw,
        )
        arms = [("p0", baseline), ("steering", edited)]
        if four:
            arms.extend(
                mediation(
                    model,
                    t,
                    prompts,
                    prefixes,
                    states,
                    baseline,
                    edited,
                    args.alpha * delta.to(args.device),
                    **kw,
                )
            )
        # Gate sees the identical unedited prefix hidden state. Reuse branches label-blind.
        if gate is not None:
            decision = branch(
                model,
                t,
                prompts,
                [[] for _ in prompts] if prompt_gate else prefixes,
                states,
                gate=gate,
                max_new_tokens=1,
                layer=args.layer,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        for i, row in enumerate(batch):
            common = {
                "id": str(row["id"]),
                "prompt": row["prompt"],
                "seed": args.seed,
                "site": args.site,
                "layer": args.layer,
                "alpha": args.alpha,
                "prompt_sha256": digest(row["prompt"]),
                "prompt_token_sha256": digest(prompts[i]),
                "native_prefix_seed": seeds[i],
            }
            for name, arm_rows in arms:
                value = arm_rows[i]
                result.append({**common, **value, "arm": name})
            if gate is not None:
                fire = decision[i]["triggered"]
                value = edited[i] if fire else baseline[i]
                result.append(
                    {
                        **common,
                        **value,
                        "arm": "gated",
                        "triggered": fire,
                        "gate_score": decision[i]["gate_score"],
                        "route_source": "steering" if fire else "p0",
                    }
                )
        emit(
            stage="generate",
            completed=min(start + args.batch_size, len(rows)),
            total=len(rows),
        )
    write_rows(out / "generations.jsonl", result)
    finish(
        out,
        "generation",
        model=identity(args.model),
        n_prompts=len(rows),
        seed=args.seed,
        layer=args.layer,
        site=args.site,
        alpha=args.alpha,
        batch_size=args.batch_size,
        early_eos_prefixes=early,
        max_tail_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        dtype=args.dtype,
        backend="hf",
        controls={
            "prefix": fixed,
            "norm_before_alpha": budget,
            "four_arm": four,
            "prompt_gate": prompt_gate,
        },
        edit_norm=float((args.alpha * delta).norm()),
        dataset_identity={"kind": "declared", "value": dataset_id}
        if dataset_id is not None
        else {"kind": "prompt-file-sha256", "value": file_hash(args.prompts)},
        direction_sha256=file_hash(Path(args.direction) / "direction.safetensors"),
        prompts_sha256=file_hash(args.prompts),
        gate_sha256=file_hash(Path(args.gate) / "COMPLETE.json") if args.gate else None,
        semantics="HF true-online paired branches; gated results composed label-blind from identical native prefixes",
        early_eos_policy="historical fixed-length prefix; EOS inside prefix does not suppress the site edit; retained in denominator",
    )


def at_norm(delta, norm):
    length = delta.float().norm()
    require(
        math.isfinite(norm) and norm > 0 and float(length) > 0 and bool(torch.isfinite(length)),
        "Invalid absolute norm",
    )
    return delta.float() * (norm / length)


def mediation(model, tokenizer, prompts, prefixes, states, baseline, edited, vector, **kw):
    """Replay a single draw counterfactually; never force a lexical constant."""
    for arm, donor, delta in [("token_only", edited, None), ("state_only", baseline, vector)]:
        first = [row["tail_ids"][0] for row in donor]
        generated = branch(
            model, tokenizer, prompts, prefixes, states, forced_first=first, delta=delta, **kw
        )
        require([row["tail_ids"][0] for row in generated] == first, "Forced first-token mismatch")
        yield arm, generated
