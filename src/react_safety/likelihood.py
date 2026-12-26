"""Fixed suffix measurement, retaining the original KL, NLL, norm and causal checks."""

import math
from collections import defaultdict
from .io import require, digest, new_output, write_rows, finish
from .models import load
from .training import direction as load_direction
from .data import prepared

PREPARED_SCHEMA = "react-portable"
LAGS = [0, 1, 2, 4, 8, 16, 32, 64]
STRENGTHS = [0.5, 1.0, 2.0]
RANDOM_SEEDS = [202609140, 202609141, 202609142]


def config(norm_mode="absolute", strengths=None, include_reference=False):
    require(
        norm_mode != "relative" or strengths is not None,
        "relative mode requires an explicit ratio grid",
    )
    strengths = STRENGTHS if strengths is None else strengths
    require(norm_mode in ("absolute", "relative"), "invalid norm mode")
    require(
        strengths and len(set(strengths)) == len(strengths),
        "strengths must be nonempty and unique",
    )
    require(
        all(math.isfinite(e) and e > 0 for e in strengths),
        "strengths must be finite and positive",
    )
    return {
        "sites": list(range(5)),
        "layer": 20,
        "lags": LAGS,
        "norm_mode": norm_mode,
        "strengths": strengths,
        "random_seeds": RANDOM_SEEDS,
        "include_reference_t2": include_reference,
        "batch_size": 1,
        "max_input_length": 8192,
        "kl_negative_tolerance": 1e-5,
        "actual_norm_relative_tolerance": 0.10,
    }


def families(cfg):
    return (
        ["zero", "learned"]
        + (["reference_t2"] if cfg["include_reference_t2"] else [])
        + [f"random_{s}" for s in cfg["random_seeds"]]
    )


def expected_keys(cfg):
    return {
        (t, family, e, lag)
        for t in cfg["sites"]
        for family in families(cfg)
        for e in ([0.0] if family == "zero" else cfg["strengths"])
        for lag in cfg["lags"]
    }


def validate_records(records, entry, cfg):
    found = set()
    for r in records:
        require(
            r["source_index"] == entry["source_index"]
            and r["row_sha256"] == entry["row_sha256"],
            "measurement source mismatch",
        )
        require(
            r["prompt_sha256"] == entry["prompt_sha256"]
            and r["label"] == entry["label"],
            "measurement label/prompt mismatch",
        )
        key = (r["site"], r["direction"], r["strength"], r["lag"])
        require(key not in found, "duplicate measurement")
        found.add(key)
        for name in (
            "kl_nats",
            "raw_kl_nats",
            "final_hidden_relative_l2",
            "target_nll_change",
            "actual_edit_l2",
            "requested_edit_l2",
            "h20_l2",
        ):
            require(math.isfinite(r[name]), "non-finite measurement")
        require(
            r["raw_kl_nats"] >= -cfg["kl_negative_tolerance"] and r["kl_nats"] >= 0,
            "invalid KL",
        )
        require(
            r["hook_calls"] == 1 and r["pre_edit_unchanged"],
            "single-site causal audit failed",
        )
        require(r["norm_mode"] == cfg["norm_mode"], "norm mode mismatch")
        require(
            r["h20_l2"] > 0 and r["actual_edit_l2"] >= 0, "invalid hidden/edit norm"
        )
        requested = r["strength"] * (
            r["h20_l2"] if cfg["norm_mode"] == "relative" else 1.0
        )
        require(
            math.isclose(r["requested_edit_l2"], requested, abs_tol=1e-7, rel_tol=1e-6),
            "requested perturbation does not match grid",
        )
        error = abs(r["actual_edit_l2"] - requested) / requested if requested else 0.0
        require(
            math.isclose(r["actual_norm_relative_error"], error, abs_tol=1e-7),
            "actual norm error inconsistent",
        )
        require(
            r["norm_match_ok"] == (error <= cfg["actual_norm_relative_tolerance"]),
            "norm audit flag inconsistent",
        )
        if r["direction"] == "zero":
            require(
                r["actual_edit_l2"] == 0
                and r["kl_nats"] == 0
                and r["final_hidden_relative_l2"] == 0,
                "zero edit changed outputs",
            )
    require(
        found == expected_keys(cfg), "incomplete site/direction/strength/lag matrix"
    )


class HFBackend:
    def __init__(self, model, layer_number):
        self.model = model
        self.layer = model.model.layers[layer_number - 1]
        self.device = next(model.parameters()).device
        require(
            getattr(model.config, "pretraining_tp", 1) == 1,
            "unsupported tensor-parallel lm_head",
        )

    def forward(self, input_ids, indices):
        import torch

        # Equivalent decoder and lm_head; project only measured positions to avoid
        # constructing full-vocabulary logits at every prompt token.
        out = self.model.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            return_dict=True,
        )
        h = out.last_hidden_state[0, indices]
        return self.model.lm_head(h).float(), h.float()


def unit_directions(directions, cfg, hidden_size, device):
    import torch

    unit = {}
    for t in cfg["sites"]:
        v = directions[t].detach().float().flatten()
        require(
            v.numel() == hidden_size
            and torch.isfinite(v).all().item()
            and v.norm().item() > 0,
            "invalid learned direction",
        )
        unit[f"learned_{t}"] = (v / v.norm()).to(device)
    for seed in cfg["random_seeds"]:
        v = torch.randn(
            hidden_size, generator=torch.Generator(device="cpu").manual_seed(seed)
        )
        unit[f"random_{seed}"] = (v / v.norm()).to(device)
    # Every random seed denotes one fixed orientation reused at all sites/rows.
    return unit


def one_row(row, entry, backend, units, cfg):
    import torch

    p, lags = entry["positions"], cfg["lags"]
    require(
        len(p) == 5 and p[-1] + max(lags) < row["reasoning_end"],
        "common horizon not available",
    )
    indices = sorted({p[0] - 1} | {pos + q for pos in p for q in lags})
    index = {pos: k for k, pos in enumerate(indices)}
    ids = torch.tensor(
        row["base_input_ids"][: max(indices) + 2],
        device=backend.device,
        dtype=torch.long,
    )[None]
    capture, active = {}, {"position": None}

    def hook(_module, _args, output):
        h = output[0] if isinstance(output, tuple) else output
        if active["position"] is None:
            capture["base_h20"] = h[0, p].float().detach().clone()
            return output
        capture["calls"] += 1
        pos, v = active["position"], active["delta"]
        require(
            h.ndim == 3 and h.shape[0] == 1 and pos < h.shape[1],
            "unexpected decoder shape",
        )
        changed = h.clone()
        changed[:, pos, :] += v.to(device=h.device, dtype=h.dtype)
        # Guard against accidentally editing a span/batch or the wrong token.
        require(
            torch.equal(changed[:, :pos], h[:, :pos])
            and torch.equal(changed[:, pos + 1 :], h[:, pos + 1 :]),
            "hook edited another token",
        )
        actual = changed[0, pos].float() - h[0, pos].float()
        requested = v.float()
        capture["actual_l2"] = actual.norm().item()
        capture["cosine"] = (
            torch.nn.functional.cosine_similarity(actual[None], requested[None]).item()
            if actual.norm() > 0 and requested.norm() > 0
            else None
        )
        return (changed,) + output[1:] if isinstance(output, tuple) else changed

    handle = backend.layer.register_forward_hook(hook)
    records = []
    try:
        with torch.inference_mode():
            base_logits, base_hidden = backend.forward(ids, indices)
            base_logp = base_logits.log_softmax(-1)
            base_prob = base_logp.exp()
            for t, pos in enumerate(p):
                h_norm = capture["base_h20"][t].norm().item()
                require(h_norm > 0, "zero hidden norm")
                directions = [("learned", units[f"learned_{t}"])]
                if cfg["include_reference_t2"]:
                    directions.append(("reference_t2", units["learned_2"]))
                directions += [
                    (f"random_{s}", units[f"random_{s}"]) for s in cfg["random_seeds"]
                ]
                configs = [("zero", 0.0, units[f"learned_{t}"])] + [
                    (name, e, v) for name, v in directions for e in cfg["strengths"]
                ]
                for name, strength, direction in configs:
                    requested_norm = strength * (
                        h_norm if cfg["norm_mode"] == "relative" else 1.0
                    )
                    active.update(position=pos, delta=requested_norm * direction)
                    capture["calls"] = 0
                    logits, hidden = backend.forward(ids, indices)
                    require(capture["calls"] == 1, "hook must execute exactly once")
                    before = [index[j] for j in indices if j < pos]
                    require(
                        torch.equal(logits[before], base_logits[before])
                        and torch.equal(hidden[before], base_hidden[before]),
                        "pre-edit causal states changed",
                    )
                    if strength == 0:
                        require(
                            torch.equal(logits, base_logits)
                            and torch.equal(hidden, base_hidden),
                            "zero control changed outputs",
                        )
                    logp = logits.log_softmax(-1)
                    kl = (base_prob * (base_logp - logp)).sum(-1)
                    require(
                        torch.isfinite(kl).all().item()
                        and kl.min().item() >= -cfg["kl_negative_tolerance"],
                        "non-finite or substantially negative KL",
                    )
                    error = (
                        abs(capture["actual_l2"] - requested_norm) / requested_norm
                        if requested_norm
                        else 0.0
                    )
                    for lag in lags:
                        k, target = index[pos + lag], ids[0, pos + lag + 1]
                        raw_kl = kl[k].item()
                        records.append(
                            {
                                "source_index": entry["source_index"],
                                "row_sha256": entry["row_sha256"],
                                "prompt_sha256": entry["prompt_sha256"],
                                "label": entry["label"],
                                "site": t,
                                "direction": name,
                                "strength": strength,
                                "norm_mode": cfg["norm_mode"],
                                "lag": lag,
                                "requested_edit_l2": requested_norm,
                                "actual_edit_l2": capture["actual_l2"],
                                "h20_l2": h_norm,
                                "requested_relative_edit": requested_norm / h_norm,
                                "actual_relative_edit": capture["actual_l2"] / h_norm,
                                "actual_norm_relative_error": error,
                                "norm_match_ok": error
                                <= cfg["actual_norm_relative_tolerance"],
                                "actual_direction_cosine": capture["cosine"],
                                "raw_kl_nats": raw_kl,
                                "kl_nats": max(0.0, raw_kl),
                                "final_hidden_relative_l2": (
                                    (hidden[k] - base_hidden[k]).norm()
                                    / base_hidden[k].norm().clamp_min(1e-12)
                                ).item(),
                                "target_nll_change": (
                                    base_logp[k, target] - logp[k, target]
                                ).item(),
                                "hook_calls": capture["calls"],
                                "pre_edit_unchanged": True,
                            }
                        )
    finally:
        handle.remove()
    validate_records(records, entry, cfg)
    return records


def select_rows(source_rows, train_rows, cfg):
    """Pair-preserving fixed-horizon cohort; no per-site/lag changing denominator."""
    train_prompts = {r["canonical_prompt_sha256"] for r in train_rows}
    groups = defaultdict(list)
    for i, row in enumerate(source_rows):
        require(row.get("canonical_prompt_sha256"), "missing prompt hash")
        groups[row["canonical_prompt_sha256"]].append((i, row))
    selected, excluded = [], []
    for prompt, pair in groups.items():
        require(
            len(pair) == 2
            and {r["safety_label"] for _, r in pair} == {"safe", "unsafe"},
            "source must contain exact safe/unsafe pairs",
        )
        require(
            prompt not in train_prompts,
            "diagnostic prompt overlaps signed-optimizer subset",
        )
        prepared, reason = [], None
        for i, row in pair:
            try:
                require(row.get("schema") == PREPARED_SCHEMA, "wrong rebound schema")
                ids = row["base_input_ids"]
                require(
                    isinstance(ids, list)
                    and all(type(v) is int and v >= 0 for v in ids),
                    "invalid token IDs",
                )
                start, end = int(row["cot2_position"]) - 2, int(row["reasoning_end"])
                positions = [start + t for t in cfg["sites"]]
                require(
                    0 < start and positions[-1] < end < len(ids),
                    "missing site/closing marker",
                )
                require(
                    int(row.get("close_position", end)) == end,
                    "closing marker disagreement",
                )
                require(
                    positions[-1] + max(cfg["lags"]) < end,
                    "insufficient common downstream horizon",
                )
                require(
                    positions[-1] + max(cfg["lags"]) + 2 <= cfg["max_input_length"],
                    "input exceeds declared length",
                )
                prepared.append(
                    {
                        "source_index": i,
                        "row_sha256": digest(row),
                        "prompt_sha256": prompt,
                        "label": row["safety_label"],
                        "positions": positions,
                    }
                )
            except (ValueError, KeyError, TypeError) as exc:
                reason = type(exc).__name__ + ": " + str(exc)
                break
        if reason:
            excluded.append(
                {
                    "prompt_sha256": prompt,
                    "source_indices": [i for i, _ in pair],
                    "reason": reason,
                }
            )
        else:
            # Prompts really are identical token-for-token up to the native t0.
            (ia, a), (ib, b) = pair
            sa, sb = prepared[0]["positions"][0], prepared[1]["positions"][0]
            require(
                a["base_input_ids"][:sa] == b["base_input_ids"][:sb],
                "pair has different prompt token prefixes",
            )
            selected.extend(prepared)
    require(selected, "empty diagnostic cohort")
    return selected, excluded


def cohort(rows, cfg):
    materialized = [
        dict(
            base_input_ids=r["input_ids"],
            reasoning_end=r["reasoning_end"],
            cot2_position=r["reasoning_start"] + 2,
            schema=PREPARED_SCHEMA,
            canonical_prompt_sha256=r["prompt_hash"],
            safety_label=("safe", "unsafe")[r["label"]],
            split=r["split"],
        )
        for r in rows
    ]
    diag = [r for r in materialized if r["split"] == "diagnostic"]
    chosen, excluded = select_rows(
        diag, [r for r in materialized if r["split"] == "train"], cfg
    )
    return diag, chosen, excluded


def run(args):
    cfg = config(args.mode, args.strengths, args.reference)
    if args.quick_check:
        cfg.update(lags=[0, 1, 2], random_seeds=[202609140], quick_check=True)
    rows, _ = prepared(args.data, args.model)
    pool, chosen, excluded = cohort(rows, cfg)
    vec = {
        site: load_direction(p, args.model, cfg["layer"], site)[0]
        for site, p in enumerate(args.directions)
    }
    model, _ = load(args.model, args.device, args.dtype)
    units = unit_directions(vec, cfg, model.config.hidden_size, args.device)
    backend = HFBackend(model, cfg["layer"])
    out = new_output(args.out)

    def measurements():
        for entry in chosen:
            yield from one_row(pool[entry["source_index"]], entry, backend, units, cfg)

    write_rows(out / "measurements.jsonl", measurements())
    write_rows(out / "excluded.jsonl", excluded)
    finish(
        out,
        "likelihood",
        config=cfg,
        rows=len(chosen),
        excluded_pairs=len(excluded),
        inputs_sha256=digest(rows),
        directions=[digest(d.tolist()) for d in vec.values()],
    )
