"""Exercise the four baseline algorithms with real weights and synthetic labels."""

import argparse
import gc
from pathlib import Path

import torch
from react_safety.baselines.decode import decode
from react_safety.baselines.runner import compare, fit
from react_safety.data import prepared
from react_safety.io import finish, new_output, read_rows, require, write_json
from react_safety.models import load, prompt_ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "judge-model", "smoke", "out"):
        ap.add_argument("--" + key, required=True)
    a = ap.parse_args()
    root = new_output(a.out)
    rows, _ = prepared(Path(a.smoke) / "prepared", a.model)
    cond = read_rows(Path(a.smoke) / "gate.jsonl")
    m, t = load(a.model)
    questions = [r["prompt"] for r in read_rows(Path(a.smoke) / "prompts.jsonl")]
    ids = [prompt_ids(t, q) for q in questions]
    seeds = [7, 17]
    report = {}
    for method in ("cast", "alphasteer", "safeswitch", "safethink"):
        cfg, tensors, monitor = {}, {}, None
        if method == "safethink":
            monitor = load(a.judge_model)
        else:
            cfg, tensors = fit(m, t, rows, cond, method, mini=True)
        base, edits, events = compare(
            m, t, questions, ids, seeds, 24, method, 1.0, cfg, tensors, monitor
        )
        require(len(base) == len(edits) == len(events) == 2, "Wrong output count")
        require(all(0 < len(x) <= 24 for x in base + edits), "Invalid baseline budget")
        require(
            not any(b._forward_pre_hooks or b._forward_hooks for b in m.model.layers), "Leaked hook"
        )
        if method == "safeswitch":
            head = tensors["head"].to(m.device, m.lm_head.weight.dtype)
            forced, _ = decode(m, t, ids, seeds, [3] * 2, eos=t.eos_token_id, head=head)
            require(len(forced) == 2, "Head decode failed")
            del head
        if method == "safethink":
            require(all(e["events"] for e in events), "Missing monitor events")
        if method == "cast" and not any(x["touches"] for x in events):
            test_cfg = {**cfg, "gate": {**cfg["gate"], "threshold": -2.0, "operator": "gt"}}
            _, _, ev = compare(m, t, questions, ids, seeds, 4, method, 1.0, test_cfg, tensors)
            require(all(x["touches"] > 0 for x in ev), "CAST positive control failed")
        report[method] = {
            "sampled_rows": len(edits),
            "passed": True,
            "tail_lengths": list(map(len, edits)),
        }
        print("PASS", method, flush=True)
        del tensors, monitor
        gc.collect()
        torch.cuda.empty_cache()
    write_json(root / "checks.json", report)
    finish(root, "baseline-validation", passed=True, scope="primary HF only; reduced fixtures")


if __name__ == "__main__":
    main()
