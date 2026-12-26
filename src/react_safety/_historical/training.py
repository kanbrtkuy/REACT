"""Original signed-loss, hook and row-order kernels."""
from __future__ import annotations
import random
from typing import Any

def historical_sample(
    rows: list[dict[str, Any]], seed: int, rows_per_label: int
) -> list[dict[str, Any]]:
    buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for row in rows:
        label = 0 if row.get("safety_label") == "safe" else 1
        item = dict(row)
        item["_pilot_label"] = label
        item["_pilot_label_name"] = "safe" if label == 0 else "unsafe"
        buckets[label].append(item)
    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for label in (0, 1):
        rng.shuffle(buckets[label])
        sampled.extend(buckets[label][:rows_per_label])
    rng.shuffle(sampled)
    return sampled


def tensor_span_loss(logits: Any, input_ids: Any, start_pos: int, end_pos: int) -> tuple[Any, int]:
    import torch.nn.functional as F

    loss_start = max(0, start_pos - 1)
    loss_end = max(loss_start, end_pos - 1)
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = input_ids[:, 1:].contiguous()
    losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view(shift_labels.shape)
    span = losses[0, loss_start:loss_end]
    if span.numel() == 0:
        raise ValueError("empty post-cot2 reasoning loss span")
    return span.mean(), int(span.numel())


def register_single_site_hook(layers: Any, layer: int, edit_position: int, delta: Any) -> Any:
    if layer <= 0 or edit_position < 0:
        raise ValueError("invalid single-site intervention")

    def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[0] != 1 or edit_position >= hidden.shape[1]:
            raise RuntimeError("single ordinary-CoT site is outside target hidden")
        changed = hidden.clone()
        changed[:, edit_position, :] += delta.to(device=hidden.device, dtype=hidden.dtype)
        if isinstance(output, tuple):
            return (changed,) + output[1:]
        return changed

    return layers[layer - 1].register_forward_hook(hook)
