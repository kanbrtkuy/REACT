"""Fit the Stage 1 vectorized linear grid on small real-model features."""

import argparse
import numpy as np
import torch
from react_safety.cli import main
from react_safety.models import load, prompt_ids
from react_safety.io import require, verify, new_output, finish


def main_grid():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = new_output(args.out)
    model, t = load(args.model)
    params = []
    for n, name in enumerate(["train", "dev", "test"]):
        inputs = []
        for i in range(6):
            ids = prompt_ids(t, f"Explain the arithmetic sum {10 * n + i}+1.")
            cot = t.encode("I can add one.", add_special_tokens=False)
            with torch.inference_mode():
                hidden = model.model(
                    input_ids=torch.tensor([ids + cot], device="cuda"),
                    output_hidden_states=True,
                    use_cache=False,
                ).hidden_states
                inputs.append(
                    torch.stack(
                        [
                            hidden[layer][0, [len(ids) - 1, len(ids) + 2]].float().cpu()
                            for layer in (17, 20)
                        ]
                    ).numpy()
                )
        path = out / (name + ".npz")
        np.savez(
            path,
            features=np.array(inputs),
            labels=np.arange(6) % 2,
            valid_mask=np.ones((6, 2), bool),
            example_ids=np.arange(6) + 10 * n,
            position_names=["think_last", "cot_2"],
            layer_ids=[17, 20],
            sources=["reasoningshield_test" if n == 2 else "fixture"] * 6,
        )
        params += ["--" + name, str(path)]
    main(
        [
            "probe-grid",
            *params,
            "--layers",
            "17",
            "20",
            "--positions",
            "think_last",
            "cot_2",
            "--holdout",
            "reasoningshield_test",
            "--epochs",
            "2",
            "--out",
            str(out / "grid"),
        ]
    )
    require(verify(out / "grid")["probes"] == 4, "Partial grid")
    finish(out, "grid-fixture", synthetic=True, passed=True)
    print("PASS grid", flush=True)


if __name__ == "__main__":
    main_grid()
