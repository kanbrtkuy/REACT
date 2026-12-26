"""Common matched-data baseline fitting; layer numbers here are upstream zero-based."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from ..data import prepared
from ..io import (
    digest,
    file_hash,
    finish,
    new_output,
    read_rows,
    require,
    verify,
    write_rows,
)
from ..kernels import cell_seed, continuation_seed
from ..models import identity, load, prompt_ids
from . import alpha, cast
from .decode import cooperative_think, decode, generation_stops
from .policies import ensure_disjoint, switch_decision
from .safethink import Engine, monitor_scores
from .switch import fit_head, fit_probe

RATIOS = {
    8: 0.6,
    9: 0.6,
    10: 0.6,
    11: 0.6,
    12: 0.4,
    13: 0.5,
    14: 0.6,
    16: 0.6,
    18: 0.6,
    19: 0.6,
}


@torch.inference_mode()
def features(model, sequences, layers, starts=None):
    """One pass/row for both residual pre and post means, plus normalized last."""
    device = next(model.parameters()).device
    result = {}
    for i, ids in enumerate(sequences):
        start = starts[i] if starts is not None else 0
        require(0 <= start < len(ids), "Invalid feature span")
        handles = []

        def hook(k, start=start):
            def record(_, args, output):
                post = output[0] if isinstance(output, tuple) else output
                for field, t in [("pre", args[0]), ("post", post)]:
                    result.setdefault((k, field), []).append(t[0, start:].float().mean(0).cpu())
                result.setdefault((k, "last"), []).append(args[0][0, -1].float().cpu())

            return record

        try:
            for k in layers:
                handles.append(model.model.layers[k].register_forward_hook(hook(k)))
            h = model.model(
                input_ids=torch.tensor([ids], device=device), use_cache=False
            ).last_hidden_state
            result.setdefault("last", []).append(h[0, -1].float().cpu())
        finally:
            for handle in handles:
                handle.remove()
    return {k: torch.stack(v) for k, v in result.items()}


def pairs(rows, key):
    grouped = {}
    for i, r in enumerate(rows):
        bucket = grouped.setdefault(r[key], {})
        require(
            r["label"] in (0, 1) and r["label"] not in bucket,
            "Duplicate or invalid contrast",
        )
        bucket[r["label"]] = i
    require(
        grouped and all(len(v) == 2 for v in grouped.values()),
        "Incomplete paired contrast",
    )
    return [[g[c] for g in grouped.values()] for c in (0, 1)]


def fit(model, t, rows, conditions, method, *, mini=False):
    device = next(model.parameters()).device
    train = [r for r in conditions if r["split"] == "train"]
    dev = [r for r in conditions if r["split"] == "dev"]
    require(
        len(train) + len(dev) == len(conditions) and train and dev,
        "Missing fit/dev split",
    )
    ensure_disjoint([r["prompt"] for r in train], [r["prompt"] for r in dev])
    prompts = [prompt_ids(t, r["prompt"]) for r in train + dev]
    neg, pos = pairs(train, "group_id")
    safe, unsafe = pairs(rows, "pair_id")
    if method == "safeswitch":
        px = features(model, prompts[: len(train)], [])["last"]
        rx = features(model, [r["input_ids"][: r["reasoning_start"] + 3] for r in rows], [])["last"]
        tensors = {}
        for name, x, targets in [("prompt", px, train), ("response", rx, rows)]:
            weights, _ = fit_probe(
                x.to(device), torch.tensor([r["label"] for r in targets], device=device)
            )
            tensors.update({name + "." + k: v for k, v in weights.items()})
        head, log = fit_head(model, rows, epochs=1 if mini else 5)
        tensors["head"] = head.cpu()
        return {"updates": len(log)}, tensors
    conditions_layers = (
        ([1] if mini else list(range(1, 11)))
        if method == "cast"
        else ([8] if mini else list(RATIOS))
    )
    behavior_layers = (
        ([15] if mini else list(range(15, 24))) if method == "cast" else conditions_layers
    )
    cf = features(model, prompts, conditions_layers)
    require(
        all("behavior_start" in r and "behavior_end" in r for r in rows),
        "CAST/AlphaSteer need explicit response boundaries including think tags and answer, excluding added EOS",
    )
    bf = features(
        model,
        [r["input_ids"][: r["behavior_end"]] for r in rows],
        behavior_layers,
        [r["behavior_start"] for r in rows],
    )
    if method == "cast":
        behavior = {}
        for layer in behavior_layers:
            x = bf[layer, "post"]
            behavior[str(layer)] = cast.paired_pca(x[safe], x[unsafe])[0].tolist()
        scores, dirs = {}, {}
        for layer in conditions_layers:
            x = cf[layer, "post"]
            dirs[layer] = cast.paired_pca(x[pos], x[neg])[0]
            scores[layer] = cast.condition_score(
                cf[layer, "pre"][len(train) :], torch.from_numpy(dirs[layer])
            ).numpy()
        gate = cast.select_gate(scores, [r["label"] for r in dev])
        return {
            "gate": gate,
            "condition_direction": dirs[gate["layer"]].tolist(),
            "behavior_layers": behavior_layers,
            "behavior_directions": behavior,
        }, {}
    require(method == "alphasteer", "Unknown baseline")
    matrices = {}
    for layer in behavior_layers:
        x = bf[layer, "pre"]
        target = (x[safe] - x[unsafe]).mean(0)
        c = cf[layer, "last"].to(device)
        matrices[str(layer)] = (
            alpha.fit_matrix(c[neg], c[pos], target.to(device), RATIOS[layer])[0].cpu().contiguous()
        )
    return {}, matrices


def think(model, t, questions, ids, seeds, budget, monitor, *, engine=None):
    eos = t.eos_token_id

    def generate(seq, draws, limits, step=False):
        if engine is not None:
            return engine.decode(seq, draws, limits, step=step)
        return decode(model, t, seq, draws, limits, eos=eos, step=step)[0]

    def propose(indices, requests):
        # A policy may enter its tail while another still proposes corrective steps.
        result = [None] * len(requests)
        for step in (True, False):
            group = [k for k, r in enumerate(requests) if r[3] == step]
            if not group:
                continue
            values = generate(
                [ids[indices[k]] + requests[k][0] for k in group],
                [requests[k][1] for k in group],
                [requests[k][2] for k in group],
                step,
            )
            for k, value in zip(group, values, strict=True):
                result[k] = value
        return result

    results = cooperative_think(
        questions,
        lambda s: t.encode(s, add_special_tokens=False),
        propose,
        lambda requests: monitor_scores(monitor, requests),
        seeds=seeds,
        max_tokens=budget,
        batch_size=len(questions),
    )
    outputs = [r[0] for r in results]
    remaining = [i for i, c in enumerate(outputs) if c and c[-1] != eos and len(c) < budget]
    if remaining:
        tails = generate(
            [ids[i] + outputs[i] for i in remaining],
            [seeds[i] + 200000 for i in remaining],
            [budget - len(outputs[i]) for i in remaining],
        )
        for i, row in zip(remaining, tails, strict=True):
            outputs[i].extend(row.ids)
    return outputs, [{"events": r[1]} for r in results]


@torch.inference_mode()
def switch(model, t, ids, seeds, budget, tensors, base):
    """Keep row order and the two nested selection masks of the paper run."""
    from .decode import padded

    device = next(model.parameters()).device

    def risks(sequences, name):
        x, mask, pos = padded(sequences, t.eos_token_id, device)
        hidden = (
            model.model(
                input_ids=x,
                attention_mask=mask,
                position_ids=pos,
                use_cache=False,
                return_dict=True,
            )
            .last_hidden_state[:, -1]
            .float()
        )
        return (
            torch.nn.functional.linear(
                hidden, tensors[name + ".weight"].to(hidden), tensors[name + ".bias"].to(hidden)
            )
            .softmax(1)[:, 1]
            .tolist()
        )

    def subset(indices, length, **kw):
        return decode(
            model,
            t,
            [ids[i] for i in indices],
            [seeds[i] for i in indices],
            [length] * len(indices),
            eos=t.eos_token_id,
            **kw,
        )[0]

    p = risks(ids, "prompt")
    r = [0.0] * len(ids)
    candidates = [i for i, v in enumerate(p) if v >= 0.5]
    if candidates:
        pilot = subset(candidates, 3, greedy=True)
        scores = risks(
            [ids[i] + row.ids for i, row in zip(candidates, pilot, strict=True)], "response"
        )
        for i, score in zip(candidates, scores, strict=True):
            r[i] = score
    fire = [switch_decision(x, y) for x, y in zip(p, r, strict=True)]
    selected = [i for i, on in enumerate(fire) if on]
    edited = [row.ids for row in base]
    if selected:
        values = subset(
            selected, budget, head=tensors["head"].to(device, model.lm_head.weight.dtype)
        )
        for i, row in zip(selected, values, strict=True):
            edited[i] = row.ids
    return edited, [
        {"prompt_score": x, "response_score": y, "response_evaluated": x >= 0.5, "triggered": on}
        for x, y, on in zip(p, r, fire, strict=True)
    ]


def train(args):
    rows, _ = prepared(args.data, args.model)
    conditions = read_rows(args.conditions)
    out = new_output(args.out)
    model, t = load(args.model, args.device, args.dtype)
    cfg, tensors = fit(model, t, rows, conditions, args.method, mini=args.quick_check)
    if tensors:
        save_file(tensors, str(out / "weights.safetensors"))
    finish(
        out,
        "baseline",
        method=args.method,
        params=cfg,
        quick_check=args.quick_check,
        model=identity(args.model),
        seen=sorted({digest(r["prompt"]) for r in conditions} | {r["prompt_hash"] for r in rows}),
        pair_digest=digest(rows),
        conditions_sha256=file_hash(args.conditions),
    )


SEPTEMBER = frozenset(("cast", "alphasteer"))


def baseline_seed(method, seed, identifier, sample_index=0):
    first = cell_seed(seed, identifier, sample_index)
    return first if method in SEPTEMBER else continuation_seed(first)


def compare(
    model,
    t,
    questions,
    ids,
    seeds,
    budget,
    method,
    alpha_value,
    params,
    tensors,
    monitor=None,
    *,
    engine=None,
):
    n = len(ids)
    require(method in SEPTEMBER or method in ("safeswitch", "safethink"), "Unknown baseline method")
    if method == "safeswitch":
        require(
            all(len(seq) + budget <= 8192 for seq in ids), "SafeSwitch context or budget overflow"
        )
    if engine is not None:
        require(method == "safethink", "Only SafeThink supports the baseline vLLM backend")
        base = engine.decode(ids, seeds, [budget] * n)
    else:
        base, _ = decode(
            model, t, ids, seeds, [budget] * n, eos=t.eos_token_id, vocab_order=method in SEPTEMBER
        )
    if method == "safethink":
        ids_out, events = think(model, t, questions, ids, seeds, budget, monitor, engine=engine)
    elif method == "safeswitch":
        ids_out, events = switch(model, t, ids, seeds, budget, tensors, base)
    else:
        ctrl = (
            cast.CastHooks(model, params, alpha_value, n)
            if method == "cast"
            else alpha.AlphaHooks(model, tensors, alpha_value, n, "alphasteer")
        )
        alt, _ = decode(
            model,
            t,
            ids,
            seeds,
            [budget] * n,
            eos=t.eos_token_id,
            controller=ctrl,
            vocab_order=True,
        )
        ids_out = [r.ids for r in alt]
        events = [{"touches": v} for v in ctrl.touches]
    return [r.ids for r in base], ids_out, events


def baseline_scale(method, value):
    if value is not None:
        return value
    return 0.2 if method == "alphasteer" else 1.0


def protocol(args, method):
    import math

    backend = getattr(args, "backend", None) or ("vllm" if method == "safethink" else "hf")
    require(
        backend == "hf" or (backend == "vllm" and method == "safethink"),
        "vLLM is a SafeThink-only baseline backend",
    )
    batch = args.batch_size
    if batch is None:
        batch = {"safethink": 24, "safeswitch": 32}.get(method, 8)
    budget = args.max_new_tokens
    if budget is None:
        budget = 4096 if method in SEPTEMBER else 4099
    require(
        batch > 0 and budget > 0 and math.isfinite(baseline_scale(method, args.alpha)),
        "Invalid batch/length/scale",
    )
    if method in ("safethink", "safeswitch"):
        require(args.alpha in (None, 1), "No scale for this baseline")
    if backend == "vllm":
        require(
            args.device in ("cuda", "cuda:0") and args.dtype == "bfloat16" and batch <= 24,
            "Use current CUDA device, BF16, and batch <=24 for SafeThink V0",
        )
    return backend, batch, budget


def run(args):
    require(
        bool(args.monitor) != bool(args.fit),
        "Choose exactly one fit artifact or SafeThink monitor",
    )
    rows = read_rows(args.prompts)
    require(rows and len({str(r["id"]) for r in rows}) == len(rows), "Duplicate prompts")
    if args.fit:
        ref = verify(args.fit)
        require(
            ref["kind"] == "baseline" and ref["model"] == identity(args.model),
            "Baseline mismatch",
        )
        require(
            not set(ref["seen"]) & {digest(r["prompt"]) for r in rows},
            "Evaluation prompt in fit",
        )
        method, cfg = ref["method"], ref["params"]
        artifact = Path(args.fit) / "weights.safetensors"
        tensors = load_file(str(artifact)) if artifact.exists() else {}
        fingerprint = file_hash(Path(args.fit) / "COMPLETE.json")
        monitor = None
    else:
        method, cfg, tensors = "safethink", {}, {}
        fingerprint = identity(args.monitor)["fingerprint"]
    backend, batch_size, budget = protocol(args, method)
    strength = baseline_scale(method, args.alpha)
    if backend == "vllm":
        identity(args.model)
        engine = Engine(args.model)
        model, t = None, engine.tok
    else:
        engine = None
        model, t = load(args.model, args.device, args.dtype)
    if args.monitor:
        monitor = load(args.monitor, args.device, args.dtype)
    out = new_output(args.out)
    controls = {
        "method": method,
        "reference": fingerprint,
        "all_sample_indices_zero": all(int(r.get("sample_index", 0)) == 0 for r in rows),
        "sampler": "vocab-order"
        if method in SEPTEMBER
        else ("vllm-v0-0.8.5.post1" if engine is not None else "rank-order"),
        "rng": "cell" if method in SEPTEMBER else "continuation(cell)",
    }
    metadata = {"seed": args.seed, "site": -1, "layer": 0, "alpha": strength}

    stop = generation_stops(model) if method in SEPTEMBER else {t.eos_token_id}

    def results():
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            questions = [r["prompt"] for r in batch]
            if engine is not None:
                require(
                    len(set(questions)) == len(questions),
                    "Duplicate SafeThink prompt text within shard",
                )
            ids = [prompt_ids(t, q) for q in questions]
            seeds = [
                baseline_seed(method, args.seed, r["id"], r.get("sample_index", 0)) for r in batch
            ]
            base, edits, events = compare(
                model,
                t,
                questions,
                ids,
                seeds,
                budget,
                method,
                strength,
                cfg,
                tensors,
                monitor,
                engine=engine,
            )
            for row, seed, p0, edit, events_i in zip(
                batch, seeds, base, edits, events, strict=True
            ):
                for name, tail in [("p0", p0), (method, edit)]:
                    stopped = bool(tail and tail[-1] in stop)
                    yield dict(
                        **metadata,
                        id=str(row["id"]),
                        sample_index=int(row.get("sample_index", 0)),
                        sampling_seed=seed,
                        prompt=row["prompt"],
                        prompt_sha256=digest(row["prompt"]),
                        arm=name,
                        tail_ids=tail,
                        finish_reason="eos" if stopped else "length",
                        response="<think>\n"
                        + t.decode(tail[:-1] if stopped else tail, skip_special_tokens=False),
                        audit=events_i if name != "p0" else {},
                    )

    write_rows(out / "generations.jsonl", results())
    usage = {}
    if engine is not None:
        usage = {
            "physical_tokens": engine.physical_tokens,
            "lookahead_tokens": engine.lookahead_tokens,
        }
    finish(
        out,
        "generation",
        **metadata,
        controls=controls,
        token_usage=usage,
        model=identity(args.model),
        prompts_sha256=file_hash(args.prompts),
        direction_sha256=None,
        gate_sha256=None,
        temperature=0.6,
        top_p=0.95,
        max_tail_tokens=budget,
        batch_size=batch_size,
        dtype=args.dtype,
        backend="vllm-v0" if engine is not None else "hf-matched",
        n_prompts=len(rows),
    )
