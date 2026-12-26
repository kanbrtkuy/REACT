"""Preserve upstream regression and pre-block, prefill-only broadcast editing.

Row-vector convention: X=H_h P, A=X.T X + lambda P.T P,
W=P pinv(A) X.T (1 r.T), and s=h_last W * alpha.
"""

from . import alpha_solver

import torch

from ..io import require


def fit_matrix(benign, harmful, target, ratio, regularization=10.0):
    require(benign.ndim == harmful.ndim == 2, "feature rank")
    require(benign.shape[1] == harmful.shape[1] == target.numel(), "feature width")
    require(benign.shape[0] > 0 and harmful.shape[0] > 0, "empty class")
    require(0 < ratio < 1 and int(benign.shape[1] * ratio) > 0, "invalid null-space ratio")
    require(regularization > 0, "nonpositive regularization")
    require(
        all(torch.isfinite(x).all() for x in (benign, harmful, target)), "nonfinite training input"
    )
    require(target.norm() > 1e-8, "degenerate target direction")
    official = alpha_solver
    # Deliberately call the pinned implementation rather than a different solver.
    projection = official.null_space_projection_l(benign, abs_nullspace_ratio=ratio)
    delta = official.cal_tilde_delta_with_regularization_l(
        harmful, projection, target, regularization, device=benign.device
    )
    matrix = official.cal_steering_matrix_l(projection, delta, device=benign.device)
    require(torch.isfinite(matrix).all(), "nonfinite fitted matrix")
    return matrix, projection


def last_indices(mask):
    require(mask.ndim == 2 and bool(mask.bool().any(1).all()), "missing real prompt token")
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    return positions.masked_fill(~mask.bool(), -1).max(1).values


def prefill_edit(hidden, matrix, strength, mask):
    indices = last_indices(mask)
    last = hidden[torch.arange(len(hidden), device=hidden.device), indices]
    shift = (last @ matrix.to(device=hidden.device, dtype=hidden.dtype)) * strength
    # Upstream broadcasts to the WHOLE prefill, not only the last prompt token.
    return hidden + shift[:, None, :], shift, last


class AlphaHooks:
    def __init__(self, model, matrices, alpha, batch_size, arm):
        require(arm in ("p0", "alphasteer"), "unknown arm")
        self.step = 0
        self.mask = None
        self.alpha = alpha if arm == "alphasteer" else 0.0
        self.touches = [0] * batch_size
        self.shift_norms = [[] for _ in range(batch_size)]
        self.relative_norms = [[] for _ in range(batch_size)]
        self.handles = []
        self.prefill_layers = set()
        for layer, matrix in matrices.items():
            self.handles.append(
                model.model.layers[int(layer)].register_forward_pre_hook(
                    self._hook(int(layer), matrix)
                )
            )

    def _hook(self, layer, matrix):
        def hook(_module, args):
            if self.step != 0 or self.alpha == 0:
                return None
            require(layer not in self.prefill_layers, "duplicate prefill edit")
            self.prefill_layers.add(layer)
            hidden = args[0]
            require(hidden.shape[:2] == self.mask.shape, "prefill mask mismatch")
            edited, shift, last = prefill_edit(hidden, matrix, self.alpha, self.mask)
            norms = shift.float().norm(dim=-1).tolist()
            relative = (
                shift.float().norm(dim=-1) / last.float().norm(dim=-1).clamp_min(1e-12)
            ).tolist()
            for i in range(len(hidden)):
                self.touches[i] += int(self.mask[i].sum())
                self.shift_norms[i].append(norms[i])
                self.relative_norms[i].append(relative[i])
            return (edited, *args[1:])

        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()
