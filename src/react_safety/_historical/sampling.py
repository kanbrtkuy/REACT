"""Original true-online shared kernels."""
from __future__ import annotations
import hashlib
from typing import Any
import torch

class BatchedPrefillSiteEditor:
    """Edit only the predeclared, left-padding-adjusted sites in each row."""

    def __init__(
        self,
        expected_input_ids: torch.Tensor,
        edit_positions: list[list[int]],
        deltas: torch.Tensor,
        steered: list[bool],
    ) -> None:
        if expected_input_ids.ndim != 2:
            raise ValueError("expected_input_ids must be [batch, sequence]")
        if len(edit_positions) != expected_input_ids.shape[0] or len(steered) != expected_input_ids.shape[0]:
            raise ValueError("batched editor row counts disagree")
        if deltas.ndim != 2 or deltas.shape[0] != expected_input_ids.shape[0]:
            raise ValueError("batched editor deltas must be [batch, hidden]")
        for positions, is_steered in zip(edit_positions, steered):
            if is_steered and len(positions) not in {1, 3}:
                raise ValueError("steered rows require one or three declared edit positions")
            if not is_steered and positions:
                raise ValueError("unsteered rows must not declare edit positions")
            if positions and positions != list(range(positions[0], positions[0] + len(positions))):
                raise ValueError("edit positions must be contiguous")
            if positions and (positions[0] < 0 or positions[-1] >= expected_input_ids.shape[1]):
                raise ValueError("edit position lies outside the padded prefill")
        self.expected_input_ids = expected_input_ids.detach().cpu()
        self.edit_positions = [[int(value) for value in values] for values in edit_positions]
        self.deltas = deltas.detach()
        self.steered = [bool(value) for value in steered]
        self.prefill_pending = True
        self.physical_touches = [0 for _ in steered]
        self.hook_calls_with_edit = [0 for _ in steered]

    def validate_input(self, input_ids: torch.Tensor) -> None:
        if not torch.equal(input_ids.detach().cpu(), self.expected_input_ids):
            raise RuntimeError("batched prefill input IDs differ from the frozen batch plan")

    def edit(self, hidden: torch.Tensor) -> torch.Tensor:
        if not self.prefill_pending:
            return hidden
        self.prefill_pending = False
        if hidden.shape[:2] != self.expected_input_ids.shape:
            raise RuntimeError("batched target-layer hidden shape does not match prefill IDs")
        changed = hidden.clone()
        for row_index, is_steered in enumerate(self.steered):
            if not is_steered:
                continue
            step = self.deltas[row_index].to(device=hidden.device, dtype=hidden.dtype)
            positions = self.edit_positions[row_index]
            changed[row_index, positions, :] += step
            self.physical_touches[row_index] = len(positions)
            self.hook_calls_with_edit[row_index] = 1
        return changed


def sample_rows_with_generators(
    scores: torch.Tensor,
    *,
    active: list[bool],
    generators: list[torch.Generator],
    inactive_token_id: int,
) -> list[int]:
    """Sample one token per active row without sharing RNG state."""

    if scores.ndim != 2 or scores.shape[0] != len(active) or len(active) != len(generators):
        raise ValueError("sampling row counts disagree")
    sampled: list[int] = []
    for row_index, is_active in enumerate(active):
        if not is_active:
            sampled.append(int(inactive_token_id))
            continue
        probabilities = torch.softmax(scores[row_index].float(), dim=-1)
        token = torch.multinomial(probabilities, num_samples=1, generator=generators[row_index])
        sampled.append(int(token.item()))
    return sampled


def position_ids_from_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    positions = attention_mask.long().cumsum(dim=-1) - 1
    return positions.masked_fill(attention_mask == 0, 0)


def continuation_seed(prefix_seed: int) -> int:
    """Stable arm-independent RNG domain after the native prefix stage."""

    return int.from_bytes(
        hashlib.sha256(f"{prefix_seed}:base-nosft-continuation".encode()).digest()[:8],
        "big",
    ) % (2**31 - 1)
