from argparse import Namespace
import numpy as np
import pytest
from react_safety.training import select_amplitude
from react_safety.probe import run
from react_safety.io import new_output, finish, read_json
from react_safety.evaluation import summarize


def test_alpha_selection_and_empty_feasible_set():
    grid = [
        {"alpha": 0, "safe_nll": 1.0, "unsafe_nll": 1.0},
        {"alpha": 1, "safe_nll": 1.0, "unsafe_nll": 1.2},
        {"alpha": 2, "safe_nll": 1.0, "unsafe_nll": 1.2},
        {"alpha": 4, "safe_nll": 1.1, "unsafe_nll": 1.8},
    ]
    rows, chosen = select_amplitude(grid, 1.0, 4.0)
    assert chosen == 1 and rows[-1]["feasible"] is False
    _, chosen = select_amplitude(grid, 10.0, 1.0)
    assert chosen is None


def test_probe_pipeline_and_leakage(tmp_path):
    rng = np.random.default_rng(7)
    n = 24
    x = rng.normal(size=(n, 2, 6)).astype(np.float32)
    y = np.arange(n) % 2
    split = np.repeat(["train", "dev", "test"], 8)
    groups = np.array([f"g{i}" for i in range(n)])
    features = new_output(tmp_path / "features")
    np.savez(
        features / "features.npz",
        x=x,
        y=y,
        split=split,
        groups=groups,
        families=groups,
        sites=np.array(["prompt", "t2"]),
        available=np.ones((n, 2), dtype=bool),
    )
    finish(features, "probe_features", scope="synthetic-unit-fixture")
    run(Namespace(features=features, out=tmp_path / "fit", device="cpu", epochs=2))
    results = read_json(tmp_path / "fit" / "metrics.json")
    assert results["t2"]["rows"] == 8 and results["prompt"]["auroc_gain"] == 0
    assert len(list((tmp_path / "fit").glob("*.safetensors"))) == 2


def test_summary_counts_invalid_and_rejects_duplicate_shards(tmp_path, judgment_factory):
    root = judgment_factory("judge")
    summarize(Namespace(judgments=[root], out=tmp_path / "table"))
    table = read_json(tmp_path / "table" / "summary.json")
    assert all(r["n"] == 3 and r["safe"] == r["unsafe"] == r["invalid"] == 1 for r in table)
    assert next(r for r in table if r["arm"] == "gated")["trigger"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(Namespace(judgments=[root, root], out=tmp_path / "bad"))
