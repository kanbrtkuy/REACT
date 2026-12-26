"""Same historical AdamW/2-logit linear recipe; test rows are not accepted."""

from collections import Counter
import numpy as np


def weights(groups):
    counts = Counter(groups)
    return np.array([1 / counts[x] for x in groups], dtype=np.float32)


def fit_linear(x, y, train, dev, groups, p, device="cpu"):
    import torch

    assert not np.intersect1d(train, dev).size and set(y[train]) == {0, 1} and set(y[dev]) == {0, 1}
    assert not set(groups[train]) & set(groups[dev])
    torch.set_num_threads(4)
    X = torch.from_numpy(x).to(device)
    Y = torch.from_numpy(y).to(device)
    ti = torch.as_tensor(train, device=device)
    vi = torch.as_tensor(dev, device=device)
    tw = torch.from_numpy(weights(groups[train])).to(device)
    tw /= tw.mean()
    vw = torch.from_numpy(weights(groups[dev])).to(device)
    vw /= vw.sum()
    mean = (X[ti] * tw[:, None]).sum(0) / tw.sum()
    std = ((X[ti].square() * tw[:, None]).sum(0) / tw.sum() - mean.square()).clamp(min=1e-6).sqrt()
    X = (X - mean) / std
    best_mean = float("inf")
    best_states = None
    search = []
    for hp in p["hyperparameters"]:
        trial = []
        states = []
        for seed in p["seeds"]:
            torch.manual_seed(seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(seed)
            model = torch.nn.Linear(x.shape[1], 2).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), **hp)
            generator = torch.Generator(device=device).manual_seed(seed)
            best = float("inf")
            saved = None
            stale = 0
            epoch_best = -1
            for epoch in range(p["epochs"]):
                perm = torch.randperm(len(ti), device=device, generator=generator)
                for start in range(0, len(ti), p["batch_size"]):
                    local = perm[start : start + p["batch_size"]]
                    take = ti[local]
                    optimizer.zero_grad(set_to_none=True)
                    loss = (
                        torch.nn.functional.cross_entropy(model(X[take]), Y[take], reduction="none")
                        * tw[local]
                    ).mean()
                    assert torch.isfinite(loss)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), p["clip_grad_norm"])
                    optimizer.step()
                with torch.inference_mode():
                    value = float(
                        (
                            torch.nn.functional.cross_entropy(model(X[vi]), Y[vi], reduction="none")
                            * vw
                        ).sum()
                    )
                if value < best - 1e-6:
                    best = value
                    saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                    epoch_best = epoch
                else:
                    stale += 1
                if stale >= p["patience"]:
                    break
            assert saved is not None
            states.append(saved)
            trial.append({"seed": seed, "dev_nll": best, "epoch": epoch_best})
        value = float(np.mean([r["dev_nll"] for r in trial]))
        search.append({"hp": hp, "seeds": trial, "mean_dev_nll": value})
        if value < best_mean:
            best_mean = value
            best_states = states
            selected = hp
    return {
        "mean": mean.cpu(),
        "std": std.cpu(),
        "state_dicts": best_states,
        "seeds": p["seeds"],
        "classes": ["safe", "unsafe"],
        "hyperparameters": selected,
    }, {"mean_dev_nll": best_mean, "search": search}
