"""Small historical kernels, kept separate for numerical parity tests."""

import hashlib
import torch
from .io import require
from .models import decoder_layer
from ._historical import training as original_training
from ._historical import sampling as original_sampling
from ._historical.online import left_pad


def cell_seed(seed, candidate_id, sample_index=0):
    payload = f"{int(seed)}\x1f{candidate_id}\x1f{int(sample_index)}\x1ftail"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") % (2**31 - 1)


def continuation_seed(seed):
    return original_sampling.continuation_seed(seed)


def positions(mask):
    return original_sampling.position_ids_from_mask(mask)


def pad(sequences, pad_id, device):
    return left_pad(sequences, pad_id, device)


def sample_rows(scores, active, generators, pad_id):
    result = original_sampling.sample_rows_with_generators(
        scores,
        active=[bool(v) for v in active],
        generators=generators,
        inactive_token_id=pad_id,
    )
    return torch.tensor(result, device=scores.device, dtype=torch.long)


def historical_order(rows, seed=7, per_label=None):
    indexed = [
        dict(safety_label="safe" if r["label"] == 0 else "unsafe", index=i)
        for i, r in enumerate(rows)
    ]
    ordered = original_training.historical_sample(
        indexed,
        seed,
        len(rows) if per_label is None else per_label,
    )
    return [rows[r["index"]] for r in ordered]


def gate_seed(seed, prompt_id):
    raw = hashlib.sha256(f"{seed}\x1f{prompt_id}\x1fgate-native-prefix".encode()).digest()
    return int.from_bytes(raw[:8], "big") % (2**31 - 1)


def span_loss(logits, ids, start, end):
    return original_training.tensor_span_loss(logits, ids, start, end)


def edit_hook(model, layer, position, delta, counter=None):
    block = decoder_layer(model, layer)
    edit = original_training.register_single_site_hook([block], 1, position, delta)
    if counter is None:
        return edit
    observe = block.register_forward_hook(lambda _m, _i, _o: counter.append(1))

    class Handles:
        def remove(self):
            edit.remove()
            observe.remove()

    return Handles()


@torch.inference_mode()
def hidden_at(model, sequences, indices, layer, pad_id):
    block = decoder_layer(model, layer)
    require(
        sequences
        and len(sequences) == len(indices)
        and all(0 <= p < len(s) for s, p in zip(sequences, indices)),
        "Readout outside sequence",
    )
    device = next(model.parameters()).device
    ids, mask = pad(sequences, pad_id, device)
    captured = []

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        offsets = [ids.shape[1] - len(s) + p for s, p in zip(sequences, indices)]
        captured.append(
            h[
                torch.arange(len(sequences), device=device),
                torch.tensor(offsets, device=device),
            ]
            .float()
            .cpu()
        )

    handle = block.register_forward_hook(hook)
    try:
        model.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions(mask),
            use_cache=False,
        )
    finally:
        handle.remove()
    require(len(captured) == 1, "Feature hook did not fire exactly once")
    return captured[0]
