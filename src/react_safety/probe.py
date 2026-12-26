"""Historical group-weighted probe fitting on explicit, identity-bound features."""

from pathlib import Path
import re
import numpy as np
import torch
from .io import require, new_output, write_json, finish, file_hash, read_rows, verify
from .probe_fit import fit_linear
from .probe_metrics import compare, alignment, loss, paired_mean_ci


def extract(args):
    from .models import load, identity, decoder_layer
    from .kernels import hidden_at

    rows = read_rows(args.input)
    require(
        args.positions
        and args.positions == sorted(set(args.positions))
        and min(args.positions) >= 0,
        "Probe positions must be sorted unique nonnegative integers",
    )
    require(
        rows
        and all(
            r["split"] in ("train", "dev", "test") and r["label"] in (0, 1, 2)
            for r in rows
        ),
        "Invalid probe schema",
    )
    model, t = load(args.model, args.device, args.dtype)
    decoder_layer(model, args.layer)
    sites = ["prompt"] + [f"t{s}" for s in args.positions]
    features = np.zeros(
        (len(rows), len(sites), model.config.hidden_size), dtype=np.float32
    )
    available = np.zeros((len(rows), len(sites)), dtype=bool)
    for i, r in enumerate(rows):
        p = r["prompt_ids"]
        c = r["continuation_ids"]
        require(p, "Missing exact or explicitly re-encoded prompt IDs")
        for j, site in enumerate(sites):
            n = 0 if site == "prompt" else int(site[1:]) + 1
            if len(c) < n:
                continue
            seq = p + c[:n]
            features[i, j] = hidden_at(
                model, [seq], [len(seq) - 1], args.layer, t.pad_token_id
            )[0].numpy()
            available[i, j] = True
    out = new_output(args.out)
    np.savez_compressed(
        out / "features.npz",
        x=features,
        available=available,
        sites=np.asarray(sites),
        y=np.asarray([r["label"] for r in rows], dtype=np.int64),
        split=np.asarray([r["split"] for r in rows]),
        groups=np.asarray([r["group_id"] for r in rows]),
        families=np.asarray([r["family_id"] for r in rows]),
    )
    finish(
        out,
        "probe_features",
        model=identity(args.model),
        layer=args.layer,
        sites=sites,
        scope=args.scope,
        input_sha256=file_hash(args.input),
    )


def run(args):
    require(args.epochs > 0, "Probe epochs must be positive")
    root = Path(args.features)
    receipt = verify(root)
    require(receipt["kind"] == "probe_features", "Expected bound probe features")
    z = np.load(root / "features.npz", allow_pickle=False)
    x = z["x"]
    y = z["y"]
    groups = z["groups"]
    families = z["families"]
    splits = z["split"]
    sites = z["sites"].tolist()
    require(
        len(sites) == len(set(sites))
        and all(re.fullmatch(r"prompt|t[0-9]+", s) for s in sites),
        "Invalid or duplicate probe site names",
    )
    require(
        "prompt" in sites and x.shape[:2] == z["available"].shape,
        "Probe dimensions/site mismatch",
    )
    require(
        np.isfinite(x).all() and set(splits) == {"train", "dev", "test"},
        "Nonfinite features or missing split",
    )
    for name in ("groups", "families"):
        values = z[name]
        require(
            all(
                not set(values[splits == a]) & set(values[splits == b])
                for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]
            ),
            "Probe split leakage",
        )
    prompt_dir = getattr(args, "prompt_features", None)
    prompt_idx = sites.index("prompt")
    prompt_ref = receipt
    if prompt_dir:
        prompt_ref = verify(prompt_dir)
        require(
            all(
                prompt_ref[k] == receipt[k]
                for k in ("kind", "input_sha256", "model", "scope")
            ),
            "Mismatched prompt source",
        )
        with np.load(Path(prompt_dir) / "features.npz", allow_pickle=False) as other:
            require(
                all(
                    np.array_equal(z[k], other[k])
                    for k in ("groups", "families", "y", "split")
                ),
                "Mismatched prompt ordering",
            )
            idx = other["sites"].tolist().index("prompt")
            require(
                other["available"][:, idx].all()
                and np.isfinite(other["x"][:, idx]).all(),
                "Missing prompt features",
            )
            x[:, prompt_idx] = other["x"][:, idx]
    mask = (y != 2) & z["available"].all(1)
    require(
        np.isin(y, [0, 1, 2]).all() and mask.any(),
        "Invalid labels/no common eligible rows",
    )
    x = x[mask].astype(np.float32)
    y = y[mask]
    groups = groups[mask]
    families = families[mask]
    splits = splits[mask]
    tr = np.flatnonzero(splits == "train")
    dv = np.flatnonzero(splits == "dev")
    te = np.flatnonzero(splits == "test")
    require(len(te) > 0, "No test rows")
    protocol = {
        "hyperparameters": [
            {"lr": lr, "weight_decay": wd}
            for lr in (0.001, 0.005)
            for wd in (0.0, 0.01)
        ],
        "seeds": [7, 17, 27],
        "epochs": args.epochs,
        "patience": 8,
        "batch_size": 4096,
        "clip_grad_norm": 1.0,
    }
    out = new_output(args.out)
    probabilities = {}
    metrics = {}
    from safetensors.torch import save_file

    # Only fit/dev rows are passed to optimizer code. Test features are used after freeze.
    fitting = np.r_[tr, dv]
    ft = np.arange(len(tr))
    fd = np.arange(len(tr), len(fitting))
    design = {name: x[:, i] for i, name in enumerate(sites)}
    joint = getattr(args, "joint", False)
    if joint:
        require({"t2", "t4"} <= set(sites), "Joint readout requires t2 and t4")
        for variant, second in (
            ("prompt_duplicate", "prompt"),
            ("joint_t2", "t2"),
            ("joint_t4", "t4"),
        ):
            design[variant] = np.concatenate([design["prompt"], design[second]], axis=1)
    for site, columns in design.items():
        fit, score = fit_linear(
            columns[fitting], y[fitting], ft, fd, groups[fitting], protocol, args.device
        )
        tensors = {"mean": fit["mean"].contiguous(), "std": fit["std"].contiguous()}
        pred = []
        xx = (torch.from_numpy(columns[te]) - fit["mean"]) / fit["std"]
        for i, state in enumerate(fit["state_dicts"]):
            tensors.update({f"{i}.{k}": v.contiguous() for k, v in state.items()})
            logits = torch.nn.functional.linear(xx, state["weight"], state["bias"])
            pred.append(logits.softmax(-1)[:, 1].numpy())
        save_file(tensors, str(out / f"{site}.safetensors"))
        probabilities[site] = np.mean(pred, axis=0)
        metrics[site] = score
    result = {
        site: compare(
            y[te],
            probabilities["prompt"],
            probabilities[site],
            groups[te],
            families[te],
            replicates=2000,
        )
        for site in design
    }
    if joint:
        extra = {}
        for name in ("joint_t2", "joint_t4"):
            pred = probabilities[name]
            extra[name] = {
                "alignment": alignment(y[te], pred, groups[te], families[te])
            }
            for base in ("prompt", "prompt_duplicate"):
                extra[name][base] = {
                    "paired": compare(
                        y[te], probabilities[base], pred, groups[te], families[te]
                    ),
                    "nll_gain": paired_mean_ci(
                        loss(y[te], probabilities[base]) - loss(y[te], pred),
                        groups[te],
                        families[te],
                    ),
                }
        write_json(out / "conditional.json", extra)
    write_json(out / "fit.json", metrics)
    write_json(out / "metrics.json", result)
    finish(
        out,
        "probe",
        protocol=protocol,
        feature_receipt_sha256=file_hash(root / "COMPLETE.json"),
        readout_scope=receipt["scope"],
        invalid_excluded=int((z["y"] == 2).sum()),
        unavailable_excluded=int(((z["y"] != 2) & ~z["available"].all(1)).sum()),
        prompt_layer=prompt_ref.get("layer"),
        cot_layer=receipt.get("layer"),
        joint=joint,
        prompt_receipt_sha256=file_hash(Path(prompt_dir or root) / "COMPLETE.json"),
        scope="single model common eligible population; 3 training-seed ensemble, not a three-generation-seed replication by itself",
    )
