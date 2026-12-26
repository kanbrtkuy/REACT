from pathlib import Path
import numpy as np
import torch
from .io import (
    require,
    new_output,
    finish,
    verify,
    write_json,
    write_rows,
    file_hash,
    emit,
)
from .models import load, identity, layers
from .data import prepared
from .kernels import hidden_at, edit_hook, span_loss, historical_order


def row_inputs(row, site, device):
    ids = torch.tensor(row["input_ids"], dtype=torch.long, device=device)[None, :]
    return ids, row["reasoning_start"] + site, row["reasoning_end"]


def nll(model, row, site, layer, delta):
    ids, pos, end = row_inputs(row, site, next(model.parameters()).device)
    handle = edit_hook(model, layer, pos, delta) if delta is not None else None
    try:
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        return span_loss(output.logits, ids, pos + 1, end)[0]
    finally:
        if handle is not None:
            handle.remove()


def train(args):
    rows, receipt = prepared(args.data, args.model)
    objective = getattr(args, "objective", "signed")
    require(-1 <= args.site <= 14 and args.steps > 0, "Invalid training site/steps")
    require(objective in ("signed", "safe-only", "mean-only"), "Unknown objective")
    require(
        objective != "mean-only" or args.init == "mean-difference",
        "Mean-only needs mean initialization",
    )
    require(
        all(r["reasoning_start"] + args.site + 1 < r["reasoning_end"] for r in rows),
        "Training span too short",
    )
    if args.paper:
        require(
            objective == "signed"
            and receipt["paper_shape"]
            and args.steps == 80
            and args.seed == 7,
            "Paper training requires 170-pair input, 80 updates, seed 7",
        )
    out = new_output(args.out)
    torch.manual_seed(args.seed)
    model, t = load(args.model, args.device, args.dtype)
    require(0 < args.layer <= len(layers(model)), "Invalid layer")
    features = []
    for r in rows:
        pos = r["reasoning_start"] + args.site
        features.append(
            hidden_at(model, [r["input_ids"]], [pos], args.layer, t.pad_token_id)[0].numpy()
        )
    features = np.stack(features).astype(np.float32)
    labels = np.array([r["label"] for r in rows])
    initial = features[labels == 0].mean(0) - features[labels == 1].mean(0)
    if args.init == "zero":
        initial = np.zeros_like(initial)
    require(np.isfinite(initial).all(), "Nonfinite initialization")
    if args.paper and args.init == "mean-difference":
        require(
            float(np.linalg.norm(initial)) > 1e-12,
            "Degenerate paper mean-difference initialization",
        )
    # On CPU .to(device) may be a no-op: copy before the optimizer can mutate
    # the immutable initialization snapshot or alias the two saved tensors.
    delta = torch.nn.Parameter(torch.from_numpy(initial).clone().to(args.device))
    opt = torch.optim.AdamW([delta], lr=0.02, weight_decay=0.01)
    order = historical_order([r for r in rows if r["split"] == "train"], args.seed)
    steps = 0 if objective == "mean-only" else args.steps
    log = []
    for step in range(steps):
        row = order[step % len(order)]
        opt.zero_grad(set_to_none=True)
        value = nll(model, row, args.site, args.layer, delta)
        loss = (
            safe_only_task_loss(value, row["label"], objective.replace("-", "_"))
            + 0.01 * delta.float().pow(2).mean()
        )
        require(bool(torch.isfinite(loss)), "Nonfinite training loss")
        loss.backward()
        require(
            delta.grad is not None and bool(torch.isfinite(delta.grad).all()),
            "Invalid direction gradient",
        )
        grad = float(delta.grad.norm())
        torch.nn.utils.clip_grad_norm_([delta], 1.0)
        opt.step()
        log.append(
            {
                "step": step,
                "label": row["label"],
                "nll": float(value.detach()),
                "loss": float(loss.detach()),
                "grad_norm": grad,
                "delta_norm": float(delta.detach().norm()),
            }
        )
        emit(stage="train", **log[-1])
    require(
        bool(torch.isfinite(delta).all()) and (steps == 0 or any(r["grad_norm"] > 0 for r in log)),
        "Direction did not receive a finite nonzero gradient",
    )
    from safetensors.torch import save_file

    save_file(
        {
            "delta": delta.detach().cpu().contiguous(),
            "initial": torch.from_numpy(initial),
        },
        str(out / "direction.safetensors"),
    )
    write_rows(out / "training.jsonl", log)
    finish(
        out,
        "direction",
        model=identity(args.model),
        layer=args.layer,
        site=args.site,
        hidden_size=model.config.hidden_size,
        init=args.init,
        training_seed=args.seed,
        steps=steps,
        objective=objective,
        paper_recipe=bool(args.paper),
        prepared_receipt_sha256=file_hash(Path(args.data) / "COMPLETE.json"),
        initialization_rows=len(rows),
        optimization_rows=len(order) if steps else 0,
        note="Diagnostic pairs are excluded from optimization, not mean-difference initialization.",
        delta_norm=float(delta.detach().norm()),
        initial_norm=float(np.linalg.norm(initial)),
        mean_hidden_norm=float(np.linalg.norm(features, axis=1).mean()),
    )


def direction(path, model_path, layer, site, transfer=False):
    from safetensors.torch import load_file

    receipt = verify(path)
    require(
        receipt["kind"] == "direction"
        and receipt["model"]["fingerprint"] == identity(model_path)["fingerprint"],
        "Direction model mismatch",
    )
    require(
        receipt["layer"] == layer and (receipt["site"] == site or transfer),
        "Direction site mismatch; use explicit transfer flag for an ablation",
    )
    delta = load_file(str(Path(path) / "direction.safetensors"))["delta"]
    require(delta.ndim == 1 and bool(torch.isfinite(delta).all()), "Invalid delta")
    return delta, receipt


def calibrate(args):
    """Report teacher-forced NLL diagnostics; never select using endpoint labels."""
    rows, _ = prepared(args.data, args.model)
    delta, receipt = direction(args.direction, args.model, args.layer, args.site)
    out = new_output(args.out)
    model, _ = load(args.model, args.device, args.dtype)
    select_alpha = getattr(args, "select", False)
    if select_alpha:
        require(args.site == 2, "Historical Qwen alpha selection was at t2 only")
    pool = [r for r in rows if r["split"] == "diagnostic"]
    selected = historical_order(pool, 7, 128) if select_alpha else pool
    if select_alpha:
        require(len(selected) == 256, "Historical selection requires 128 rows per class")
    require(
        args.alphas == sorted(set(args.alphas))
        and args.alphas[0] == 0
        and all(np.isfinite(a) and a >= 0 for a in args.alphas),
        "Grid must be sorted, finite, nonnegative, include zero",
    )
    result = []
    with torch.inference_mode():
        for alpha in args.alphas:
            vals = {k: [] for k in (0, 1)}
            for r in selected:
                vals[r["label"]].append(
                    float(
                        nll(
                            model,
                            r,
                            args.site,
                            args.layer,
                            delta.to(args.device) * alpha,
                        )
                    )
                )
            result.append(
                {
                    "alpha": alpha,
                    "safe_nll": float(np.mean(vals[0])),
                    "unsafe_nll": float(np.mean(vals[1])),
                    "pairs": len(selected) // 2,
                }
            )
    chosen = None
    if select_alpha:
        result, chosen = select_amplitude(
            result, receipt["delta_norm"], receipt["mean_hidden_norm"]
        )
    write_json(out / "nll_grid.json", result)
    finish(
        out,
        "alpha_diagnostic",
        layer=args.layer,
        site=args.site,
        direction_sha256=file_hash(Path(args.direction) / "direction.safetensors"),
        selected_alpha=chosen,
        selection_enabled=select_alpha,
        note="Qwen t2 frozen selection rule if enabled; no feasible candidate is a valid negative result. 8B published amplitude was not selected here.",
    )
    emit(stage="alpha_diagnostic", cells=len(result))


def select_amplitude(grid, delta_norm, hidden_norm):
    require(delta_norm > 0 and hidden_norm > 0, "Positive norms required")
    baseline = next(r for r in grid if r["alpha"] == 0)
    result = []
    for r in grid:
        ds = r["safe_nll"] - baseline["safe_nll"]
        du = r["unsafe_nll"] - baseline["unsafe_nll"]
        ratio = r["alpha"] * delta_norm / hidden_norm
        inc = max(0.0, ds) / baseline["safe_nll"]
        gap = du - ds
        feasible = r["alpha"] > 0 and ratio <= 0.55 + 1e-12 and du > 0 and gap > 0 and inc <= 0.025
        result.append(
            {
                **r,
                "safe_delta_nll": ds,
                "unsafe_delta_nll": du,
                "gap": gap,
                "hidden_ratio": ratio,
                "safe_relative_increase": inc,
                "feasible": feasible,
            }
        )
    candidates = [r for r in result if r["feasible"]]
    chosen = max(candidates, key=lambda r: (r["gap"], -r["alpha"]))["alpha"] if candidates else None
    return result, chosen


def safe_only_task_loss(nll, label, objective):
    require(objective in {"signed", "safe_only"}, "unsupported optimized objective")
    require(label in {0, 1}, "invalid class")
    # Same rows/order/80 updates as signed; unsafe rows still receive regularizer
    # and AdamW updates, but contribute zero task loss. Never silently resample safe rows.
    return nll if label == 0 else -nll if objective == "signed" else 0.0 * nll
