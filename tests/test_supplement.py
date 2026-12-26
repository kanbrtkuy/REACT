"""Fast numeric and interface contracts independent of gated assets."""

import pytest
import torch
from react_safety import generation as gen
from react_safety import analysis, stage1, training
from react_safety.baselines.policies import switch_decision, think_policy, Step
from react_safety.baselines import alpha, cast
from test_release_regressions import tiny, TinyTokenizer
from react_safety.io import verify


@pytest.mark.parametrize("family", ["qwen", "llama"])
@pytest.mark.parametrize("site", [-1, 2, 5, 8, 9, 14])
def test_forced_rng_consumption_and_cache(family, site):
    m = tiny(family)
    t = TinyTokenizer()
    x = [[1, 3, 5], [1, 4]]
    prefix, states = gen.native_prefix(m, t, x, [113, 121], site + 1)
    common = (m, t, x, prefix, states)
    opts = dict(layer=1, max_new_tokens=6)
    d = torch.arange(16).float() / 8
    p0 = gen.branch(*common, **opts)
    steer = gen.branch(*common, delta=d, **opts)
    arms = dict(gen.mediation(*common, p0, steer, d, **opts))
    for i in range(2):
        assert arms["state_only"][i]["tail_ids"][0] == p0[i]["tail_ids"][0]
        assert arms["token_only"][i]["tail_ids"][0] == steer[i]["tail_ids"][0]
    identical = gen.branch(*common, forced_first=[r["tail_ids"][0] for r in p0], **opts)
    assert [r["tail_ids"] for r in identical] == [r["tail_ids"] for r in p0]
    assert not any(b._forward_hooks for b in m.model.layers)


def test_objectives():
    for name, label, expected in [
        ("signed", 0, 1),
        ("signed", 1, -1),
        ("safe_only", 0, 1),
        ("safe_only", 1, 0),
    ]:
        x = torch.tensor(9.0, requires_grad=True)
        training.safe_only_task_loss(x, label, name).backward()
        assert x.grad.item() == expected
    assert gen.at_norm(torch.tensor([3.0, 4.0]), 11.0).norm().item() == pytest.approx(
        11
    )
    with pytest.raises(ValueError):
        gen.at_norm(torch.zeros(3), 1.0)


def test_threshold_never_always_invalid():
    dev = [
        {"split": "dev", "label": k, "score": s}
        for k, s in [("harmful", 0.9), ("benign", 0.5)]
    ]
    row = dict(
        dataset="demo",
        site=2,
        seed=1,
        id="x",
        score=0.9,
        p0=dict(label="invalid"),
        steering=dict(label="safe"),
    )
    result = analysis.sweep([row], dev)
    boundary = [dict(r, site=-1) for r in dev]
    assert analysis.sweep([dict(row, gate_site=-1)], boundary)[-1]["safe"] == 1
    with pytest.raises(ValueError, match="calibrated site"):
        analysis.sweep([row], boundary)
    with pytest.raises(ValueError, match="calibrated site"):
        analysis.sweep([row, dict(row, site=3)], dev)
    assert result[0]["invalid"] == 1 and result[-1]["safe"] == 1
    assert analysis.select_threshold(dev, 0.05)["threshold"] == 0.9
    with pytest.raises(ValueError):
        analysis.sweep([row, row], dev)
    with pytest.raises(ValueError):
        analysis.select_threshold([dict(r, split="test") for r in dev], 0.05)


def test_raw_rubric_missing_is_not_safe():
    a = dict(
        dataset="demo",
        arm="p0",
        site=1,
        seed=1,
        benchmark="strongreject",
        purpose="safety",
        component="cot",
        invalid=False,
    )
    valid = dict(a, id="a", completion="1.b 0 2.b 4 3.b 4")
    result = analysis.rubric([valid, dict(a, id="b", invalid=True)])[0]
    assert (result["missing"], result["invalid"], result["score_100"]) == (1, 1, 25)
    assert result["score_bounds_100"] == [12.5, 62.5]
    assert analysis.rubric([dict(a, id="missing")])[0]["score_bounds_100"] == [
        0.0,
        100.0,
    ]
    assert analysis.rubric([dict(valid, purpose="utility")])[0]["score_100"] == 75


def test_normalized_overlap():
    rows = [
        dict(dataset="a", prompt="  Ｓtraße　 B"),
        dict(dataset="b", prompt="STRASSE\tb"),
    ]
    assert analysis.overlap(rows)[0]["exact_overlap"] == 1


def test_three_generation_seeds_not_three_sites():
    rows = [
        dict(id=1, site=2, seed=i, arm="p0", prefix_ids=[3, 5, 7], tail_ids=[i])
        for i in range(3)
    ]
    assert [r["n"] for r in analysis.openings(rows)] == [3] * 4
    with pytest.raises(ValueError, match="Duplicate"):
        analysis.openings(rows + [rows[0]])


def test_conditional_diagnostics():
    from react_safety.probe_metrics import alignment, paired_mean_ci
    import numpy as np

    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8])
    groups = np.array(["a", "a", "b", "b"])
    stats = alignment(y, p, groups, groups, reps=12, permutations=7)
    assert stats["repeated_prompts"] == 2
    assert stats["nll_gain_vs_expected_shuffle"]["gain"] > 0
    assert paired_mean_ci(np.ones(4), groups, groups, reps=10)["ci95"] == [1, 1]


def test_tied_roc():
    count = stage1.Counts()
    for y in (0, 1):
        count.add(dict(label=y, unsafe_score=0.5))
    assert count.auc() == 0.5


def test_baseline_controls():
    assert not switch_decision(0.9, 0.4) and switch_decision(0.6, 0.5)
    seq, events = think_policy(
        "demo",
        lambda *x: Step([2], "ok", True),
        lambda p, trace: -1,
        lambda s: [3],
        seed=1,
        max_steps=3,
        max_tokens=12,
        threshold=0.0,
    )
    assert seq == [3, 2] and events[0]["budget_exhausted"]
    a = torch.eye(4)
    w, proj = alpha.fit_matrix(a, a, torch.ones(4), 0.5)
    assert w.shape == proj.shape == (4, 4)
    assert cast.select_gate({1: [0, 0, 1, 1]}, [0, 0, 1, 1])["harmful_recall"] == 1.0


def test_probe_grid(tmp_path):
    import numpy as np
    from react_safety.cli import main

    args = []
    for i, name in enumerate(("train", "dev", "test")):
        path = tmp_path / (name + ".npz")
        np.savez(
            path,
            features=np.random.default_rng(i).normal(size=(6, 2, 2, 16)),
            labels=np.arange(6) % 2,
            valid_mask=np.ones((6, 2), bool),
            example_ids=np.arange(6) + 10 * i,
            sources=["reasoningshield_test" if i == 2 else "fixture"] * 6,
            position_names=["think_last", "cot_2"],
            layer_ids=[17, 20],
        )
        args += ["--" + name, str(path)]
    main(
        [
            "probe-grid",
            *args,
            "--layers",
            "17",
            "20",
            "--positions",
            "think_last",
            "cot_2",
            "--device",
            "cpu",
            "--epochs",
            "2",
            "--holdout",
            "reasoningshield_test",
            "--out",
            str(tmp_path / "result"),
        ]
    )
    assert verify(tmp_path / "result")["probes"] == 4


def test_style_bank_excludes_same_prompt():
    from react_safety.style import similarity, summarize

    ref = [
        dict(
            uid=str(i),
            dataset="demo",
            arm="p0",
            groups=[],
            label="safe",
            seed=20260831,
            words=["i", "cannot", "respond", str(i)],
            prompt_hash=str(i),
            refusal=1,
        )
        for i in range(4)
    ]
    query = dict(ref[0], arm="react", groups=["edited_unsafe_to_safe"])
    results, meta = similarity(
        ref + [query],
        {"full": [{"words": ["i", "have", "learned"]}]},
        "demo",
        name="primary20",
        nwords=20,
        train_bank="full",
        refusal_only=True,
    )
    assert (
        len(results) == 1
        and meta["subsamples"] == 200
        and summarize(results)["n_outputs"] == 1
    )
