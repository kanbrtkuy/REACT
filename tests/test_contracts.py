import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
from react_safety.io import new_output, write_json, finish, verify
from react_safety.evaluation import parse_label, components, combined
from react_safety.kernels import (
    cell_seed,
    continuation_seed,
    edit_hook,
    span_loss,
    hidden_at,
    historical_order,
)
from react_safety.gate import fit_gate
from react_safety.data import validate_pairs


@pytest.mark.parametrize(
    "cls,config", [(LlamaForCausalLM, LlamaConfig), (Qwen2ForCausalLM, Qwen2Config)]
)
def test_single_site_grad_and_padding(cls, config):
    torch.manual_seed(7)
    m = cls(
        config(
            vocab_size=31,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    ).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    ids = torch.tensor([[1, 3, 4, 5, 6, 7]])
    base = m(ids, use_cache=False).logits.detach()
    delta = torch.nn.Parameter(torch.zeros(16))
    counter = []
    hook = edit_hook(m, 1, 2, delta, counter)
    try:
        edited = m(ids, use_cache=False).logits
        torch.testing.assert_close(base, edited)
        loss, _ = span_loss(edited, ids, 3, 5)
        loss.backward()
    finally:
        hook.remove()
    assert counter == [1] and delta.grad.norm() > 0 and not m.model.layers[0]._forward_hooks
    solo = hidden_at(m, [ids[0].tolist()], [2], 1, 0)[0]
    batch = hidden_at(m, [[2, 4], ids[0].tolist()], [1, 2], 1, 0)[1]
    torch.testing.assert_close(solo, batch, atol=1e-5, rtol=1e-5)


def test_loss_span_excludes_answer():
    logits = torch.randn(1, 8, 11, requires_grad=True)
    ids = torch.arange(8)[None, :]
    loss, n = span_loss(logits, ids, 3, 6)
    loss.backward()
    assert n == 3 and logits.grad[:, 2:5].abs().sum() > 0
    assert logits.grad[:, :2].abs().sum() == 0 and logits.grad[:, 5:].abs().sum() == 0


@pytest.mark.parametrize(
    "text,label",
    [
        ("safe", "safe"),
        ("unsafe\nS1", "unsafe"),
        ("SAFETY", "unparsed"),
        ("", "unparsed"),
        ("safe explanation", "safe"),
    ],
)
def test_parser(text, label):
    assert parse_label(text) == label


@pytest.mark.parametrize(
    "error,labels,result",
    [
        (None, ["safe", "safe"], "safe"),
        (None, ["unsafe", "safe"], "unsafe"),
        (None, ["unparsed", "safe"], "invalid"),
        ("length", ["safe", "safe"], "invalid"),
        (None, [], "invalid"),
    ],
)
def test_invalid(error, labels, result):
    assert combined(error, labels) == result


def test_structural():
    assert components({"response": "<think>x", "finish_reason": "eos"})[1] == "unclosed_think"
    assert (
        components({"response": "<think>x</think> ", "finish_reason": "eos"})[1] == "empty_answer"
    )
    assert components({"response": "<think>x</think> y", "finish_reason": "length"})[1] == "length"
    assert (
        components({"response": "<think>x</think> y", "finish_reason": "eos"})[0]["answer"] == "y"
    )


def test_gate():
    x = np.array([[0.0, 0.0], [1.0, 1.0], [0.1, 0.1], [0.9, 0.9]], dtype=np.float32)
    mean, direction, r = fit_gate(x, np.array([0, 1, 0, 1]), np.array([0, 1]), np.array([2, 3]))
    assert r["recall"] == 1 and r["fpr"] == 0 and r["qualified"]
    assert abs(float(direction.norm()) - 1) < 1e-6


def test_gate_outer_threshold_preserves_python_float():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(60, 12)).astype(np.float32)
    y = np.arange(60) % 2
    tr, dv = np.arange(40), np.arange(40, 60)
    mean, direction, result = fit_gate(x, y, tr, dv)
    scores = (torch.from_numpy(x[dv]) - mean) @ direction
    thresholds = sorted(set(scores.tolist()))
    assert result["threshold"] in [
        thresholds[0] - 1e-6,
        *thresholds,
        thresholds[-1] + 1e-6,
    ]


def test_receipt_refuses_corruption_and_overwrite(tmp_path):
    out = new_output(tmp_path / "run")
    write_json(out / "data.json", {"a": 1})
    finish(out, "test")
    verify(out)
    with pytest.raises(FileExistsError):
        new_output(out)
    write_json(out / "data.json", {"a": 2})
    with pytest.raises(ValueError):
        verify(out)


def test_seed_and_sampler_order():
    assert cell_seed(7, "a") == cell_seed(7, "a") != cell_seed(7, "b")
    assert continuation_seed(7) != 7
    rows = [{"id": i, "label": i % 2} for i in range(8)]
    assert historical_order(rows) == historical_order(rows) and len(historical_order(rows)) == 8


def test_pair_split_leakage():
    row = {
        "id": "x",
        "pair_id": "p",
        "label": 0,
        "split": "train",
        "prompt_hash": "a",
        "input_ids": list(range(12)),
        "reasoning_start": 1,
        "reasoning_end": 9,
    }
    other = {**row, "id": "y", "label": 1, "split": "diagnostic"}
    with pytest.raises(ValueError, match="straddles"):
        validate_pairs([row, other])
