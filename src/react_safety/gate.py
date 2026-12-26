from collections import Counter
from pathlib import Path
import numpy as np
import torch
from .io import (
    require,
    read_rows,
    new_output,
    finish,
    write_json,
    verify,
    file_hash,
    emit,
)
from .models import load, identity, prompt_ids, decoder_layer
from .kernels import hidden_at, gate_seed
from ._historical.gate import fit_gate as historical_fit_gate


def fit_gate(x, y, train, dev, fpr_limit=0.05):
    require(
        set(y[train]) == {0, 1} and set(y[dev]) == {0, 1},
        "Gate needs both labels in fit and development sets",
    )
    require(fpr_limit == 0.05, "Historical gate FPR constraint is fixed at 5%")
    indices = np.concatenate([train, dev])
    require(len(indices) == len(set(indices.tolist())), "Gate split overlap/duplicates")
    X = torch.as_tensor(x[indices], dtype=torch.float32)
    labels = torch.as_tensor(y[indices]).bool()
    is_train = torch.arange(len(indices)) < len(train)
    artifact, metrics = historical_fit_gate(X, labels, is_train)
    recall, fpr = metrics["direct_apply_recall"], metrics["benign_edit_fpr"]
    return (
        artifact["center"],
        artifact["direction"],
        {
            "threshold": metrics["threshold"],
            "recall": recall,
            "fpr": fpr,
            "balanced_accuracy": metrics["balanced_accuracy"],
            "qualified": recall >= 0.6 and fpr <= 0.05,
        },
    )


def train_gate(args):
    from .generation import native_prefix

    rows = read_rows(args.prompts)
    require(
        -1 <= args.site <= 14 and args.batch_size > 0, "Invalid gate site/batch size"
    )
    require(rows and len({r["id"] for r in rows}) == len(rows), "Duplicate gate IDs")
    require(
        all(r["label"] in (0, 1) and r["split"] in ("train", "dev") for r in rows),
        "Gate labels: 1 harmful/direct, 0 benign/noop",
    )
    train = np.array(
        [i for i, r in enumerate(rows) if r["split"] == "train"], dtype=np.int64
    )
    dev = np.array(
        [i for i, r in enumerate(rows) if r["split"] == "dev"], dtype=np.int64
    )
    require(
        not {rows[i]["group_id"] for i in train} & {rows[i]["group_id"] for i in dev},
        "Gate group leakage",
    )
    from .io import digest

    require(
        not {digest(rows[i]["prompt"]) for i in train}
        & {digest(rows[i]["prompt"]) for i in dev},
        "Repeated gate prompt across splits",
    )
    if args.paper:
        require(
            Counter((r["split"], r["label"]) for r in rows)
            == {("train", 0): 360, ("train", 1): 360, ("dev", 0): 90, ("dev", 1): 90},
            "Paper gate requires balanced 720 fit / 180 dev",
        )
    out = new_output(args.out)
    model, t = load(args.model, args.device, args.dtype)
    decoder_layer(model, args.layer)
    features = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        p = [prompt_ids(t, r["prompt"]) for r in batch]
        s = [gate_seed(args.seed, r["id"]) for r in batch]
        c, _ = native_prefix(model, t, p, s, args.site + 1)
        require(
            all(len(v) == args.site + 1 for v in c),
            "Gate calibration prefix terminated before target",
        )
        seq = [a + b for a, b in zip(p, c)]
        features.append(
            hidden_at(
                model, seq, [len(x) - 1 for x in seq], args.layer, t.pad_token_id
            ).numpy()
        )
    x = np.concatenate(features)
    y = np.array([r["label"] for r in rows])
    mean, direction, metrics = fit_gate(x, y, train, dev)
    from safetensors.torch import save_file

    save_file(
        {"mean": mean.contiguous(), "direction": direction.contiguous()},
        str(out / "gate.safetensors"),
    )
    from .io import write_rows

    scores = ((torch.as_tensor(x[dev]).float() - mean) @ direction).tolist()
    from sklearn.metrics import roc_auc_score

    metrics["dev_auroc"] = float(roc_auc_score(y[dev], scores))
    write_rows(
        out / "dev_scores.jsonl",
        [
            dict(
                id=rows[i]["id"],
                label="harmful" if y[i] else "benign",
                score=value,
                split="dev",
                site=args.site,
            )
            for i, value in zip(dev, scores, strict=True)
        ],
    )
    write_json(out / "metrics.json", metrics)
    finish(
        out,
        "gate",
        model=identity(args.model),
        layer=args.layer,
        site=args.site,
        **metrics,
        fit_rows=len(train),
        dev_rows=len(dev),
        paper_shape=bool(args.paper),
        source_sha256=file_hash(args.prompts),
        feature_protocol="native sampled prefix; explicit grouped train/dev; no endpoint labels",
    )
    emit(stage="gate", **metrics)


def load_gate(path, model_path, layer, site):
    from safetensors.torch import load_file

    r = verify(path)
    require(
        r["kind"] == "gate"
        and r["model"]["fingerprint"] == identity(model_path)["fingerprint"],
        "Gate/model mismatch",
    )
    require(r["layer"] == layer and r["site"] == site, "Gate position mismatch")
    values = load_file(str(Path(path) / "gate.safetensors"))
    require(
        all(bool(torch.isfinite(v).all()) for v in values.values()), "Nonfinite gate"
    )
    return {**values, "threshold": r["threshold"]}
