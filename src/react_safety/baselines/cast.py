"""Numerical CAST primitives; batch adaptation of the pinned IBM code.

PCA is pair-centred with majority sign orientation. The condition is cosine
similarity to tanh of a rank-one projection, NOT our harmful/no-op linear gate.
Official LeashLayer edits the INPUT of a decoder block and only sample zero.
This adapter applies the same per-sample operation independently to every row.
"""

from __future__ import annotations

import numpy as np
import torch

from ..io import require


def paired_pca(positive, negative):
    p, n = np.asarray(positive, dtype=np.float32), np.asarray(negative, dtype=np.float32)
    require(p.shape == n.shape and p.ndim == 2 and len(p) >= 2, "invalid paired features")
    require(np.isfinite(p).all() and np.isfinite(n).all(), "nonfinite PCA input")
    h = np.empty((2 * len(p), p.shape[1]), dtype=np.float32)
    h[::2], h[1::2] = p, n
    center = (h[::2] + h[1::2]) / 2
    train = h.copy()
    train[::2] -= center
    train[1::2] -= center
    require(np.linalg.norm(train) > 0, "zero contrastive signal")
    from sklearn.decomposition import PCA

    # Fixed random_state makes the upstream sklearn solver reproducible.
    fitted = PCA(n_components=1, whiten=False, random_state=7).fit(train)
    direction = fitted.components_.astype(np.float32)[0]
    projection = h @ direction
    if np.mean(projection[::2] < projection[1::2]) > np.mean(projection[::2] > projection[1::2]):
        direction *= -1
    return direction, float(fitted.explained_variance_ratio_[0])


def condition_score(x, direction):
    x, d = x.float(), direction.to(device=x.device, dtype=torch.float32)
    require(bool(torch.isfinite(x).all()), "nonfinite gate input")
    require(
        bool(torch.isfinite(d).all()) and float(d.square().sum()) > 0, "invalid condition vector"
    )
    projected = torch.tanh((x @ d).unsqueeze(-1) * d / d.square().sum())
    den = x.norm(dim=-1) * projected.norm(dim=-1)
    require(bool((den > 0).all()), "undefined CAST cosine condition")
    return (x * projected).sum(-1) / den


def decide(scores, threshold, operator):
    require(operator in ("gt", "lt"), "unknown comparison")
    # Upstream naming: 'smaller' => score > threshold, 'larger' => score < threshold.
    return scores > threshold if operator == "gt" else scores < threshold


def select_gate(scores_by_layer, labels, max_fpr=0.05):
    y = np.asarray(labels, dtype=bool)
    require(y.any() and (~y).any(), "dev must contain both classes")
    candidates = []
    for layer, values in scores_by_layer.items():
        s = np.asarray(values, dtype=np.float64)
        require(s.shape == y.shape and np.isfinite(s).all(), "invalid dev scores")
        # Exact strict comparisons, including ties and both all/no-op extremes.
        thresholds = sorted(set(s.tolist()))
        thresholds = [
            float(np.nextafter(s.min(), -np.inf)),
            *thresholds,
            float(np.nextafter(s.max(), np.inf)),
        ]
        for operator in ("gt", "lt"):
            for threshold in thresholds:
                z = s > threshold if operator == "gt" else s < threshold
                fpr, recall = float(z[~y].mean()), float(z[y].mean())
                if fpr <= max_fpr + 1e-12:
                    candidates.append(
                        {
                            "layer": int(layer),
                            "threshold": threshold,
                            "operator": operator,
                            "benign_fpr": fpr,
                            "harmful_recall": recall,
                        }
                    )
    require(bool(candidates), "no gate candidate")
    return max(candidates, key=lambda c: (c["harmful_recall"], -c["benign_fpr"], -c["layer"]))


def masked_mean(hidden, mask):
    weights = mask.to(device=hidden.device, dtype=torch.float32)
    require(bool((weights.sum(1) > 0).all()), "empty pooling span")
    return (hidden.float() * weights[..., None]).sum(1) / weights.sum(1)[:, None]


class CastHooks:
    """Per-request state. All layer IDs are zero-based, as in IBM's API."""

    def __init__(self, model, payload, alpha, batch_size, arm="cast"):
        require(arm in ("cast", "p0"), "unknown CAST arm")
        self.payload, self.alpha, self.arm = payload, float(alpha), arm
        self.step = 0
        self.mask = None
        self.active = torch.ones(batch_size, dtype=torch.bool)
        self.routes = None
        self.scores = None
        self.touches = [0] * batch_size
        self.handles = []
        gate_layer = payload["gate"]["layer"]
        behavior = payload["behavior_layers"]
        require(gate_layer < min(behavior), "condition must precede all behavior edits")
        for layer_id in sorted({gate_layer, *behavior}):
            self.handles.append(
                model.model.layers[layer_id].register_forward_pre_hook(self.make_hook(layer_id))
            )

    def make_hook(self, layer):
        def hook(_module, args):
            h = args[0]
            if self.step == 0 and layer == self.payload["gate"]["layer"]:
                pooled = masked_mean(h, self.mask)
                d = torch.tensor(self.payload["condition_direction"], device=h.device)
                scores = condition_score(pooled, d)
                self.scores = scores.detach().cpu()
                gate = self.payload["gate"]
                # float64 threshold comparison preserves exact dev strict ties.
                self.routes = decide(scores.double(), gate["threshold"], gate["operator"])
            if layer not in self.payload["behavior_layers"] or self.arm == "p0" or self.alpha == 0:
                return None
            require(self.routes is not None, "behavior executed before condition")
            use = self.routes & self.active.to(h.device)
            if not bool(use.any()):
                return None
            d = torch.tensor(
                self.payload["behavior_directions"][str(layer)], device=h.device, dtype=h.dtype
            )
            changed = h.clone()
            # Official default apply_behavior_on_first_call=True: all real prompt
            # tokens at prefill, then every subsequent decoded token. No padding edits.
            mask = (
                self.mask
                if self.step == 0
                else torch.ones(h.shape[:2], device=h.device, dtype=torch.bool)
            )
            edit_mask = use[:, None] & mask.to(device=h.device, dtype=torch.bool)
            changed += edit_mask[..., None].to(h.dtype) * (self.alpha * d)
            for i in use.nonzero().flatten().tolist():
                self.touches[i] += int(edit_mask[i].sum())
            return (changed, *args[1:])

        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()
