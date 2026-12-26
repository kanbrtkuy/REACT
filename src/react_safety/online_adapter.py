"""Portable input/output adapter around the historical true-online kernels."""

from argparse import Namespace
from types import SimpleNamespace

import torch
from transformers import TemperatureLogitsWarper, TopPLogitsWarper

from ._historical.online import sample_trajectory, run_arm_batch
from .io import require, digest
from .kernels import hidden_at
from .models import decoder_layer, layers, eos_ids


@torch.inference_mode()
def native_prefix(model, t, prompts, seeds, count, temperature=0.6, top_p=0.95):
    require(0 <= count <= 15, "Native prefix must end at boundary or t0-t14")
    prefixes, snapshots = sample_trajectory(
        model=model,
        prompt_ids=prompts,
        pad_token_id=t.pad_token_id,
        device=next(model.parameters()).device,
        seeds=seeds,
        draws=count,
        temperature_warper=TemperatureLogitsWarper(temperature),
        top_p_warper=TopPLogitsWarper(top_p),
    )
    return prefixes, [states[-1] for states in snapshots]


@torch.inference_mode()
def branch(
    model,
    t,
    prompts,
    prefixes,
    states,
    *,
    layer,
    delta=None,
    gate=None,
    forced_first=None,
    max_new_tokens=4096,
    temperature=0.6,
    top_p=0.95,
):
    decoder_layer(model, layer)
    require(len(prompts) == len(prefixes) == len(states) > 0, "Branch row counts disagree")
    count = len(prefixes[0])
    require(
        0 <= count <= 15 and all(len(p) == count for p in prefixes),
        "Branch needs one fixed boundary or t0-t14 site per batch",
    )
    require(max_new_tokens > 0, "Positive continuation budget required")
    device = next(model.parameters()).device
    scores = [None] * len(prefixes)
    fire = [True] * len(prefixes)
    if gate is not None:
        sequences = [p + c for p, c in zip(prompts, prefixes)]
        hidden = hidden_at(
            model, sequences, [len(s) - 1 for s in sequences], layer, t.pad_token_id
        ).to(device)
        values = (hidden - gate["mean"].to(device)) @ gate["direction"].to(device)
        scores = values.cpu().tolist()
        fire = (values >= gate["threshold"]).cpu().tolist()

    def decode(vector):
        warper = TopPLogitsWarper(top_p)
        if forced_first is not None:
            warper = FirstDraw(warper, forced_first)
        return run_arm_batch(
            model=model,
            tokenizer=t,
            layers=layers(model),
            jobs=[SimpleNamespace(cell=SimpleNamespace(prompt_ids=p)) for p in prompts],
            prefixes=prefixes,
            rng_states=states,
            arm=f"cot_{count - 1}",
            delta=vector,
            delta_info=None,
            args=Namespace(scale=1.0, layer=layer, max_new_tokens=max_new_tokens),
            pad_id=t.pad_token_id,
            eos_ids=eos_ids(t, model),
            device=device,
            hidden_size=model.config.hidden_size,
            identity={},
            temperature_warper=TemperatureLogitsWarper(temperature),
            top_p_warper=warper,
            batch_index=0,
            plan_id="portable",
        )

    # Full identical batch shapes and paired RNG; select before looking at labels.
    if delta is None:
        chosen = decode(None)
    elif all(fire):
        chosen = decode(delta)
    elif not any(fire):
        chosen = decode(None)
    else:
        p0, steering = decode(None), decode(delta)
        chosen = [steering[i] if on else p0[i] for i, on in enumerate(fire)]
    result = []
    for i, row in enumerate(chosen):
        tail = row["tail_ids"]
        visible = tail[:-1] if tail and tail[-1] in eos_ids(t, model) else tail
        result.append(
            {
                **row,
                "response": "<think>\n"
                + t.decode(prefixes[i] + visible, skip_special_tokens=False),
                "prefix_ids": prefixes[i],
                "triggered": bool(fire[i]) if gate is not None else None,
                "gate_score": scores[i],
                "prefix_sha256": digest(prefixes[i]),
                "tail_sha256": digest(tail),
            }
        )
    return result


class FirstDraw:
    """Override just one draw, still consuming one sample per row."""

    def __init__(self, warper, token_ids):
        self.warper = warper
        self.first = token_ids

    def __call__(self, ids, scores):
        if self.first is None:
            return self.warper(ids, scores)
        first, self.first = self.first, None
        require(
            len(first) == len(scores) and all(0 <= i < scores.shape[-1] for i in first),
            "Invalid forced tokens",
        )
        indices = torch.as_tensor(first, dtype=torch.long, device=scores.device)
        return torch.full_like(scores, -torch.inf).scatter_(1, indices[:, None], 0.0)
