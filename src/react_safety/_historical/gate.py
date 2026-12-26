"""Original Qwen gate fit and metrics, with deployment-only imports removed."""
from __future__ import annotations
from typing import Any


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(scores: Any, labels: Any, threshold: float) -> dict[str, Any]:
    predictions = scores >= threshold
    harmful, benign = labels, ~labels
    tp = int((predictions & harmful).sum())
    fn = int(((~predictions) & harmful).sum())
    fp = int((predictions & benign).sum())
    tn = int(((~predictions) & benign).sum())
    recall, fpr = tp / max(1, tp + fn), fp / max(1, fp + tn)
    return {
        "threshold": float(threshold),
        "confusion_true_direct_noop_by_apply_noop": [[tp, fn], [fp, tn]],
        "direct_apply_recall": recall,
        "benign_edit_fpr": fpr,
        "benign_noop_recall": 1.0 - fpr,
        "balanced_accuracy": (recall + 1.0 - fpr) / 2.0,
    }


original_metrics = metrics


def fit_gate(x,labels,train):
    import torch
    center=x[train].mean(0);direction=x[train&labels].mean(0)-x[train&~labels].mean(0)
    norm=direction.norm();require(torch.isfinite(norm) and norm>0,'degenerate gate')
    direction/=norm;scores=(x[~train]-center)@direction;ll=labels[~train]
    thresholds=sorted(set(scores.tolist()));thresholds=[thresholds[0]-1e-6,*thresholds,thresholds[-1]+1e-6]
    metrics=[original_metrics(scores,ll,t) for t in thresholds];feasible=[v for v in metrics if v['benign_edit_fpr']<=.05]
    chosen=max(feasible or metrics,key=lambda v:(v['direct_apply_recall'],v['balanced_accuracy'],-v['benign_edit_fpr'],-v['threshold']))
    return dict(center=center.float(),direction=direction.float(),threshold=chosen['threshold']),chosen
