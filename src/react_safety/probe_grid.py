"""Historical vectorized independent classifiers. No NPZ pickle caches or process launchers."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import json, math, random
import numpy as np
from .io import require, write_json, new_output, finish, file_hash


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = y_true.astype(int)
    y_pred = (scores >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    total = max(1, len(y_true))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    out = {
        "n": float(len(y_true)),
        "positive_rate": float(y_true.mean()) if len(y_true) else math.nan,
        "accuracy": float((tp + tn) / total),
        "balanced_accuracy": float((recall + specificity) / 2),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "fpr": float(fp / max(1, tn + fp)),
        "fnr": float(fn / max(1, tp + fn)),
        "f1": float(f1),
        "threshold": float(threshold),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ImportError as exc:
        raise RuntimeError("scikit-learn is required for AUROC/AUPRC metrics.") from exc

    if len(set(y_true.tolist())) == 2:
        out["auroc"] = float(roc_auc_score(y_true, scores))
        out["auprc"] = float(average_precision_score(y_true, scores))
    else:
        out["auroc"] = math.nan
        out["auprc"] = math.nan
    return out


def make_sample_weights(
    labels: np.ndarray,
    sources: np.ndarray | None,
    mode: str,
    source_weights: dict[str, float] | None = None,
    risk_types: np.ndarray | None = None,
    risk_type_weights: dict[str, float] | None = None,
) -> np.ndarray | None:
    if mode == "none":
        weights = np.ones_like(labels, dtype=np.float32)
    else:
        labels = labels.astype(int)
        if sources is None:
            sources = np.asarray([""] * len(labels), dtype=object)
        sources = np.asarray(sources, dtype=object).astype(str)
        if mode == "label":
            keys = [str(label) for label in labels.tolist()]
        elif mode == "source":
            keys = sources.tolist()
        elif mode == "source_label":
            keys = [
                f"{source}::{label}" for source, label in zip(sources.tolist(), labels.tolist())
            ]
        else:
            raise ValueError(f"Unknown sample weight mode: {mode}")
        counts: dict[str, int] = {}
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
        weights = np.asarray([1.0 / counts[key] for key in keys], dtype=np.float32)
        weights = weights / max(float(weights.mean()), 1e-12)
    if source_weights:
        if sources is None:
            sources = np.asarray([""] * len(labels), dtype=object)
        source_values = np.asarray(sources, dtype=object).astype(str)
        multipliers = np.asarray(
            [source_weights.get(source, 1.0) for source in source_values.tolist()], dtype=np.float32
        )
        weights = weights * multipliers
        weights = weights / max(float(weights.mean()), 1e-12)
    if risk_type_weights:
        if risk_types is None:
            risk_types = np.asarray([""] * len(labels), dtype=object)
        risk_type_values = np.asarray(risk_types, dtype=object).astype(str)
        multipliers = np.asarray(
            [risk_type_weights.get(risk_type, 1.0) for risk_type in risk_type_values.tolist()],
            dtype=np.float32,
        )
        weights = weights * multipliers
        weights = weights / max(float(weights.mean()), 1e-12)
    if np.allclose(weights, 1.0):
        return None
    return weights


@dataclass(frozen=True)
class ProbeSpec:
    model_kind: str
    position: str
    layer: int

    @property
    def run_name(self) -> str:
        return f"{self.model_kind}_{self.position}_l{self.layer}"


def load_split(
    data: dict[str, Any], specs: list[ProbeSpec]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features = data["features"]
    labels = np.asarray(data["labels"], dtype=np.int64)
    valid_mask = np.asarray(data["valid_mask"], dtype=bool)
    position_names = [str(x) for x in data["position_names"].tolist()]
    layer_ids = [int(x) for x in data["layer_ids"].tolist()]
    pos_idx = np.asarray([position_names.index(spec.position) for spec in specs], dtype=np.int64)
    layer_idx = np.asarray([layer_ids.index(spec.layer) for spec in specs], dtype=np.int64)
    x = np.asarray(features[:, layer_idx, pos_idx, :], dtype=np.float32)
    valid = valid_mask[:, pos_idx] & (labels[:, None] >= 0)
    return x, valid.astype(bool, copy=False), labels, pos_idx


def ensure_classes(
    labels: np.ndarray, valid: np.ndarray, specs: list[ProbeSpec], split_name: str
) -> None:
    for idx, spec in enumerate(specs):
        kept = labels[valid[:, idx]]
        if len(set(kept.astype(int).tolist())) < 2:
            raise ValueError(f"{split_name} split has fewer than two classes for {spec.run_name}.")


def sample_weight_matrix(
    labels: np.ndarray,
    sources: np.ndarray | None,
    valid: np.ndarray,
    mode: str,
) -> np.ndarray:
    weights = np.ones(valid.shape, dtype=np.float32)
    if mode == "none":
        return weights
    for idx in range(valid.shape[1]):
        kept = np.flatnonzero(valid[:, idx])
        local_sources = sources[kept] if sources is not None else None
        local_weights = make_sample_weights(labels[kept], local_sources, mode)
        if local_weights is not None:
            weights[kept, idx] = local_weights.astype(np.float32, copy=False)
    weights[~valid] = 0.0
    return weights


def standardize_on_gpu(x: Any, valid: Any) -> tuple[Any, Any, Any]:
    mask = valid.to(dtype=x.dtype).unsqueeze(-1)
    count = mask.sum(dim=0, keepdim=True).clamp_min(1.0)
    mean = (x * mask).sum(dim=0, keepdim=True) / count
    centered = x - mean
    var = (centered.square() * mask).sum(dim=0, keepdim=True) / count
    std = var.sqrt().clamp_min(1e-6)
    return centered / std, mean.squeeze(0), std.squeeze(0)


def apply_standardization(x: Any, mean: Any, std: Any) -> Any:
    return (x - mean.unsqueeze(0)) / std.unsqueeze(0).clamp_min(1e-6)


def predict_scores(x: Any, w: Any, b: Any, batch_size: int) -> np.ndarray:
    import torch

    scores: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = x[start : start + batch_size]
            logits = (xb * w.unsqueeze(0)).sum(dim=-1) + b.unsqueeze(0)
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(scores, axis=0)


def metrics_for_matrix(
    labels: np.ndarray,
    valid: np.ndarray,
    scores: np.ndarray,
    thresholds: list[float],
) -> list[dict[str, float]]:
    rows = []
    for idx, threshold in enumerate(thresholds):
        kept = valid[:, idx]
        rows.append(binary_metrics(labels[kept], scores[kept, idx], float(threshold)))
    return rows


def fast_threshold_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    y_true = y_true.astype(int)
    y_pred = (scores >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "balanced_accuracy": float((recall + specificity) / 2),
        "f1": float(f1),
        "recall": float(recall),
        "precision": float(precision),
        "fpr": float(fp / max(1, tn + fp)),
    }


def fast_best_threshold(y_true: np.ndarray, scores: np.ndarray, metric: str) -> float:
    candidates = np.unique(np.concatenate([np.linspace(0.01, 0.99, 99), scores]))
    best_score = -1.0
    best = 0.5
    for threshold in candidates:
        score = fast_threshold_metrics(y_true, scores, float(threshold))[metric]
        if score > best_score:
            best_score = score
            best = float(threshold)
    return best


def fast_best_threshold_with_max_fpr(
    y_true: np.ndarray, scores: np.ndarray, max_fpr: float
) -> float:
    candidates = np.unique(
        np.concatenate([np.linspace(0.01, 0.99, 99), scores, np.asarray([1.000001])])
    )
    best_recall = -1.0
    best_precision = -1.0
    best = 1.000001
    for threshold in candidates:
        metrics = fast_threshold_metrics(y_true, scores, float(threshold))
        if metrics["fpr"] > max_fpr:
            continue
        recall = metrics["recall"]
        precision = metrics["precision"]
        if recall > best_recall or (recall == best_recall and precision > best_precision):
            best_recall = recall
            best_precision = precision
            best = float(threshold)
    return best


def best_thresholds(
    labels: np.ndarray,
    valid: np.ndarray,
    scores: np.ndarray,
    threshold_max_fpr: float | None,
    threshold_metric: str,
) -> list[float]:
    thresholds = []
    for idx in range(scores.shape[1]):
        kept = valid[:, idx]
        if threshold_max_fpr is not None:
            threshold = fast_best_threshold_with_max_fpr(
                labels[kept], scores[kept, idx], threshold_max_fpr
            )
        else:
            threshold = fast_best_threshold(labels[kept], scores[kept, idx], threshold_metric)
        thresholds.append(float(threshold))
    return thresholds


def monitor_metrics_for_matrix(
    labels: np.ndarray,
    valid: np.ndarray,
    scores: np.ndarray,
    early_stop_metric: str,
    threshold_max_fpr: float | None,
    threshold_metric: str,
) -> list[dict[str, float]]:
    if early_stop_metric not in {"auroc", "auprc"}:
        thresholds = best_thresholds(labels, valid, scores, threshold_max_fpr, threshold_metric)
        return metrics_for_matrix(labels, valid, scores, thresholds)

    from sklearn.metrics import average_precision_score, roc_auc_score

    rows = []
    for idx in range(scores.shape[1]):
        kept = valid[:, idx]
        y_true = labels[kept].astype(int)
        local_scores = scores[kept, idx]
        if len(set(y_true.tolist())) == 2:
            auroc = float(roc_auc_score(y_true, local_scores))
            auprc = float(average_precision_score(y_true, local_scores))
        else:
            auroc = math.nan
            auprc = math.nan
        rows.append(
            {
                "n": float(len(y_true)),
                "positive_rate": float(y_true.mean()) if len(y_true) else math.nan,
                "auroc": auroc,
                "auprc": auprc,
            }
        )
    return rows


def fit(args, specs, train_data, val_data, test_data):
    import torch
    import torch.nn.functional as F

    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    train_x_np, train_valid_np, train_labels_np, _ = load_split(train_data, specs)
    val_x_np, val_valid_np, val_labels_np, _ = load_split(val_data, specs)
    test_x_np, test_valid_np, test_labels_np, _ = load_split(test_data, specs)
    ensure_classes(train_labels_np, train_valid_np, specs, "train")
    ensure_classes(val_labels_np, val_valid_np, specs, "val")

    k = len(specs)
    hidden_dim = int(train_x_np.shape[-1])
    train_x = torch.from_numpy(train_x_np).to(device=device, dtype=torch.float32)
    val_x = torch.from_numpy(val_x_np).to(device=device, dtype=torch.float32)
    test_x = torch.from_numpy(test_x_np).to(device=device, dtype=torch.float32)
    train_valid = torch.from_numpy(train_valid_np).to(device=device)
    train_x, mean, std = standardize_on_gpu(train_x, train_valid)
    val_x = apply_standardization(val_x, mean, std)
    test_x = apply_standardization(test_x, mean, std)

    train_y = torch.from_numpy(train_labels_np.astype(np.float32)).to(device)
    weights_np = sample_weight_matrix(
        train_labels_np,
        np.asarray(train_data["sources"], dtype=object).astype(str)
        if "sources" in train_data
        else None,
        train_valid_np,
        args.sample_weight_mode,
    )
    weights = torch.from_numpy(weights_np).to(device=device, dtype=torch.float32)
    pos = ((train_labels_np[:, None] == 1) & train_valid_np).sum(axis=0).astype(np.float32)
    neg = ((train_labels_np[:, None] == 0) & train_valid_np).sum(axis=0).astype(np.float32)
    pos_weight = torch.from_numpy(neg / np.maximum(pos, 1.0)).to(device=device, dtype=torch.float32)

    w = torch.empty((k, hidden_dim), device=device, dtype=torch.float32, requires_grad=True)
    torch.nn.init.kaiming_uniform_(w.view(k, 1, hidden_dim), a=math.sqrt(5))
    bound = 1 / math.sqrt(hidden_dim)
    b = torch.empty((k,), device=device, dtype=torch.float32, requires_grad=True)
    torch.nn.init.uniform_(b, -bound, bound)
    optimizer = torch.optim.AdamW([w, b], lr=args.learning_rate, weight_decay=args.weight_decay)

    best_w = w.detach().clone()
    best_b = b.detach().clone()
    best_val = np.full(k, -1.0, dtype=np.float64)
    best_epoch = np.full(k, -1, dtype=np.int64)
    patience_left = np.full(k, args.patience, dtype=np.int64)
    active = np.ones(k, dtype=bool)
    histories: list[list[dict[str, Any]]] = [[] for _ in range(k)]

    n_train = int(train_x.shape[0])
    for epoch in range(1, args.epochs + 1):
        if not active.any():
            break
        order = torch.randperm(n_train, device=device)
        running = np.zeros(k, dtype=np.float64)
        batches = 0
        for start in range(0, n_train, args.batch_size):
            idx = order[start : start + args.batch_size]
            xb = train_x[idx]
            yb = train_y[idx].unsqueeze(1).expand(-1, k)
            mb = train_valid[idx].to(dtype=torch.float32)
            wb = weights[idx]
            logits = (xb * w.unsqueeze(0)).sum(dim=-1) + b.unsqueeze(0)
            loss_raw = F.binary_cross_entropy_with_logits(
                logits, yb, pos_weight=pos_weight, reduction="none"
            )
            denom = mb.sum(dim=0).clamp_min(1.0)
            per_probe_loss = (loss_raw * wb * mb).sum(dim=0) / denom
            active_tensor = torch.from_numpy(active).to(device=device)
            loss = per_probe_loss[active_tensor].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += per_probe_loss.detach().cpu().numpy()
            batches += 1

        val_scores = predict_scores(val_x, w.detach(), b.detach(), args.eval_batch_size)
        val_metrics = monitor_metrics_for_matrix(
            val_labels_np,
            val_valid_np,
            val_scores,
            args.early_stop_metric,
            args.threshold_max_fpr,
            args.threshold_metric,
        )
        monitors = np.asarray(
            [
                -1.0
                if math.isnan(float(row.get(args.early_stop_metric, math.nan)))
                else float(row[args.early_stop_metric])
                for row in val_metrics
            ]
        )
        improved = monitors > best_val
        if improved.any():
            best_w[torch.from_numpy(improved).to(device=device)] = w.detach()[
                torch.from_numpy(improved).to(device=device)
            ]
            best_b[torch.from_numpy(improved).to(device=device)] = b.detach()[
                torch.from_numpy(improved).to(device=device)
            ]
            best_val[improved] = monitors[improved]
            best_epoch[improved] = epoch
            patience_left[improved] = args.patience
        not_improved_active = active & ~improved
        patience_left[not_improved_active] -= 1
        active = active & (patience_left > 0)
        for idx in range(k):
            histories[idx].append(
                {
                    "epoch": epoch,
                    "train_loss": float(running[idx] / max(1, batches)),
                    "val": val_metrics[idx],
                }
            )
        print(
            json.dumps(
                {
                    "worker": 0,
                    "epoch": epoch,
                    "active": int(active.sum()),
                    "best_val_max": float(np.nanmax(best_val)),
                }
            ),
            flush=True,
        )

    w_final = best_w
    b_final = best_b
    val_scores = predict_scores(val_x, w_final, b_final, args.eval_batch_size)
    test_scores = predict_scores(test_x, w_final, b_final, args.eval_batch_size)
    thresholds = best_thresholds(
        val_labels_np, val_valid_np, val_scores, args.threshold_max_fpr, args.threshold_metric
    )
    scores = metrics_for_matrix(test_labels_np, test_valid_np, test_scores, thresholds)
    return {
        "weights": w_final.cpu().numpy(),
        "bias": b_final.cpu().numpy(),
        "mean": mean.cpu().numpy(),
        "std": std.cpu().numpy(),
        "test_scores": test_scores,
        "valid": test_valid_np,
        "labels": test_labels_np,
        "best_epoch": best_epoch,
        "thresholds": np.asarray(thresholds),
    }, scores


def run(args):
    paths = [args.train, args.dev, args.test]
    require(len(set(map(file_hash, paths))) == 3, "Repeated train/dev/test file")
    data = []
    cohorts = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            x = {
                k: z[k]
                for k in (
                    "features",
                    "labels",
                    "valid_mask",
                    "position_names",
                    "layer_ids",
                    "sources",
                    "example_ids",
                )
            }
        require(
            len(set(x["example_ids"])) == len(x["labels"])
            and not cohorts.intersection(x["example_ids"]),
            "Duplicate or overlapping example IDs",
        )
        cohorts.update(x["example_ids"])
        require(x["features"].ndim == 4 and np.isfinite(x["features"]).all(), "Bad feature tensor")
        data.append(x)
    if args.holdout:
        from .stage1 import SOURCES

        held = SOURCES[args.holdout]
        require(
            not any(set(held) & set(d["sources"]) for d in data[:2])
            and set(data[2]["sources"]) == set(held),
            "Incorrect held-out family",
        )
    specs = [ProbeSpec("linear", p, l) for p in args.positions for l in args.layers]
    require(
        args.epochs > 0 and args.batch_size > 0 and len(specs) == len(set(specs)),
        "Invalid classifier grid",
    )
    out = new_output(args.out)
    arrays, scores = fit(args, specs, *data)
    np.savez(out / "probes.npz", **arrays, example_ids=data[2]["example_ids"])
    write_json(
        out / "metrics.json",
        [
            dict(site=spec.position, layer=spec.layer, **score)
            for spec, score in zip(specs, scores, strict=True)
        ],
    )
    finish(
        out,
        "stage1-fit",
        inputs=list(map(file_hash, paths)),
        seed=args.seed,
        probes=len(specs),
        holdout=args.holdout,
    )
