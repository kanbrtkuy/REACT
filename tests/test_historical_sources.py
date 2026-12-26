"""Provenance and fixed-prefix regression tests for restored historical code."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from react_safety._historical import gate, online, sampling, training
from react_safety import kernels
from react_safety.gate import fit_gate
from react_safety.online_adapter import native_prefix
from test_release_regressions import tiny, TinyTokenizer


def test_extracted_source_hashes():
    manifest = json.loads((Path(__file__).parents[1] / "docs/HISTORICAL_CODE.json").read_text())
    symbols = {}
    for module in (gate, online, sampling, training):
        source = Path(module.__file__).read_text()
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                text = "\n".join(source.splitlines()[start - 1 : node.end_lineno]) + "\n"
                symbols[node.name] = hashlib.sha256(text.encode()).hexdigest()
    assert len(manifest["symbols"]) == 14
    for record in manifest["symbols"]:
        assert symbols[record["symbol"]] == record["released_symbol_sha256"]
        if record["modification"].startswith("none;"):
            assert record["original_symbol_sha256"] == record["released_symbol_sha256"]


def test_native_prefix_does_not_stop_at_eos(monkeypatch):
    model, tokenizer = tiny(), TinyTokenizer()
    monkeypatch.setattr(
        sampling,
        "sample_rows_with_generators",
        lambda scores, **kwargs: [tokenizer.eos_token_id] * len(kwargs["active"]),
    )
    prefixes, states = native_prefix(model, tokenizer, [[1, 7]], [7], 5)
    assert prefixes == [[2] * 5] and len(states) == 1


def test_gate_adapter_exact_original_fit():
    rng = np.random.default_rng(81)
    x = rng.normal(size=(60, 12)).astype("float32")
    y = np.arange(60) % 2
    mean, direction, result = fit_gate(x, y, np.arange(40), np.arange(40, 60))
    original, metrics = gate.fit_gate(
        torch.tensor(x), torch.tensor(y).bool(), torch.arange(60) < 40
    )
    assert torch.equal(mean, original["center"])
    assert torch.equal(direction, original["direction"])
    assert result["threshold"] == original["threshold"]
    assert result["recall"] == metrics["direct_apply_recall"]
    assert result["fpr"] == metrics["benign_edit_fpr"]


def test_row_order_adapter_preserves_original_ids():
    rows = [dict(id=str(i), label=i % 2) for i in range(60)]
    converted = [
        dict(id=r["id"], safety_label="safe" if r["label"] == 0 else "unsafe") for r in rows
    ]
    original = training.historical_sample(converted, 7, 12)
    assert [r["id"] for r in kernels.historical_order(rows, 7, 12)] == [r["id"] for r in original]
