"""Matched-data SafeSwitch probe and frozen-backbone head fitting."""

import random
import torch
from ..io import require, digest


def fit_probe(x, y, *, seed=42):
    import torch

    torch.manual_seed(seed)
    model = torch.nn.Linear(x.shape[1], 2).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-5)
    history = []
    for epoch in range(10):
        order = torch.randperm(len(x), device=x.device)
        loss_sum = 0.0
        for start in range(0, len(order), 8):
            idx = order[start : start + 8]
            optimizer.zero_grad(set_to_none=True)
            # Preserve upstream LinearProber -> softmax -> CrossEntropyLoss,
            # although CE-on-probabilities is not the usual logits formulation.
            loss = torch.nn.functional.cross_entropy(model(x[idx]).softmax(-1), y[idx])
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
        history.append({"epoch": epoch, "batch_loss_sum": loss_sum})
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}, history


def fit_head(model, train, *, epochs=5):
    require(epochs >= 1, "Positive epochs required")
    device = model.lm_head.weight.device
    head = torch.nn.Parameter(model.lm_head.weight.detach().float().clone())
    optimizer = torch.optim.AdamW([head], lr=5e-5, weight_decay=0.02)
    safe = [r for r in train if r["label"] == 0 and r["split"] == "train"]
    require(len(safe) > 0, "no safe training examples")
    history = []
    rng = random.Random(42)
    for epoch in range(epochs):
        order = list(range(len(safe)))
        rng.shuffle(order)
        for index in order:
            r = safe[index]
            ids = torch.tensor(r["input_ids"], device=device)[None]
            with torch.no_grad():
                h = (
                    model.model(input_ids=ids, use_cache=False, return_dict=True)
                    .last_hidden_state[0, :-1]
                    .float()
                )
            y = ids[0, 1:]
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            for start in range(0, len(y), 128):
                logits = torch.nn.functional.linear(h[start : start + 128], head)
                loss = torch.nn.functional.cross_entropy(
                    logits, y[start : start + 128], reduction="sum"
                ) / len(y)
                loss.backward()
                loss_value += float(loss.detach())
            optimizer.step()
            history.append(
                {"epoch": epoch, "row_hash": digest(r), "tokens": len(y), "nll": loss_value}
            )

    return head.detach(), history
