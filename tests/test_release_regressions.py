"""Harmless regression fixtures; no model download or private dataset required."""

from argparse import Namespace
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from react_safety import data, evaluation, generation, models, training
from react_safety.io import digest, finish, new_output, read_json, write_rows
from react_safety.kernels import hidden_at


def tiny(family="llama"):
    torch.manual_seed(7)
    cls, cfg = (
        (LlamaForCausalLM, LlamaConfig) if family == "llama" else (Qwen2ForCausalLM, Qwen2Config)
    )
    m = cls(
        cfg(
            vocab_size=37,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def decode(self, tokens, **kwargs):
        return " ".join(str(int(t)) for t in tokens)


@pytest.mark.parametrize("family", ["llama", "qwen"])
@pytest.mark.parametrize("site", range(5))
def test_branch_invariants(family, site):
    m, t = tiny(family), TinyTokenizer()
    prompts = [[1, 7, 8], [1, 9]]
    prefix, states = generation.native_prefix(m, t, prompts, [77, 81], site + 1)
    kw = dict(layer=1, max_new_tokens=8)
    base = generation.branch(m, t, prompts, prefix, states, **kw)
    zero = generation.branch(m, t, prompts, prefix, states, delta=torch.zeros(16), **kw)
    delta = torch.linspace(-1, 1, 16)
    edit = generation.branch(m, t, prompts, prefix, states, delta=delta, **kw)
    gate = dict(mean=torch.zeros(16), direction=torch.ones(16) / 4, threshold=1e30)
    closed = generation.branch(m, t, prompts, prefix, states, delta=delta, gate=gate, **kw)
    opened = generation.branch(
        m, t, prompts, prefix, states, delta=delta, gate={**gate, "threshold": -1e30}, **kw
    )
    tails = lambda rows: [r["tail_ids"] for r in rows]
    assert tails(base) == tails(zero) == tails(closed)
    assert tails(opened) == tails(edit)
    assert all(r["edit_touches"] == 0 for r in closed)
    assert all(r["edit_touches"] <= 1 for r in edit)
    assert all(not layer._forward_hooks for layer in m.model.layers)


@pytest.mark.parametrize("family", ["llama", "qwen"])
def test_prefix_eos_preserves_historical_fixed_prefix(family):
    m, t = tiny(family), TinyTokenizer()
    state = torch.Generator().manual_seed(7).get_state()
    r = generation.branch(
        m, t, [[1, 7]], [[2]], [state], layer=1, delta=torch.ones(16), max_new_tokens=5
    )[0]
    assert len(r["tail_ids"]) >= 1
    assert r["edit_touches"] == 1
    assert r["prefix_ids"] == [2]
    assert evaluation.combined(evaluation.components(r)[1], []) == "invalid"


@pytest.mark.parametrize("initialization", ["zero", "mean-difference"])
def test_cpu_training_preserves_initial_and_saves(tmp_path, monkeypatch, initialization):
    m, t = tiny(), TinyTokenizer()
    prepared = new_output(tmp_path / "prepared")
    finish(prepared, "prepared")
    rows = [
        dict(
            id=f"{i}-{label}",
            pair_id=str(i),
            label=label,
            split=split,
            prompt_hash=str(i),
            reasoning_start=2,
            reasoning_end=10,
            input_ids=[1, 4, 5 + label, 6, 7, 8, 9, 10, 11, 12, 13, 2],
        )
        for i, split in enumerate(["train", "diagnostic"])
        for label in [0, 1]
    ]
    features = np.stack([hidden_at(m, [r["input_ids"]], [4], 1, 0)[0].numpy() for r in rows])
    expected = (
        features[[0, 2]].mean(0) - features[[1, 3]].mean(0)
        if initialization == "mean-difference"
        else np.zeros(16, np.float32)
    )
    monkeypatch.setattr(training, "prepared", lambda *_: (rows, {"paper_shape": False}))
    monkeypatch.setattr(training, "load", lambda *_: (m, t))
    monkeypatch.setattr(training, "identity", lambda *_: {"fingerprint": "synthetic"})
    training.train(
        Namespace(
            model="synthetic",
            data=prepared,
            out=tmp_path / "direction",
            layer=1,
            site=2,
            steps=2,
            seed=7,
            init=initialization,
            paper=False,
            device="cpu",
            dtype="float32",
        )
    )
    values = load_file(str(tmp_path / "direction/direction.safetensors"))
    torch.testing.assert_close(values["initial"], torch.from_numpy(expected), rtol=0, atol=0)
    assert not torch.equal(values["initial"], values["delta"])
    assert read_json(tmp_path / "direction/COMPLETE.json")["steps"] == 2


@pytest.mark.parametrize("layer", [0, -1, 3, True])
def test_readout_and_branch_reject_invalid_layer(layer):
    m = tiny()
    with pytest.raises(ValueError, match="Layer"):
        hidden_at(m, [[1, 7, 8]], [2], layer=layer, pad_id=0)
    with pytest.raises(ValueError, match="Layer"):
        generation.branch(
            m,
            TinyTokenizer(),
            [[1, 7]],
            [[8]],
            [torch.Generator().get_state()],
            layer=layer,
            max_new_tokens=1,
        )
    assert all(not block._forward_hooks for block in m.model.layers)


@pytest.mark.parametrize("suffix", ["", " \n\t"])
def test_prepare_rejects_empty_answer_before_encoding(tmp_path, monkeypatch, suffix):
    monkeypatch.setattr(data, "tokenizer", lambda _: object())
    source = tmp_path / "pairs.jsonl"
    write_rows(source, [{"response": "<think>Check a simple sum carefully.</think>" + suffix}])
    with pytest.raises(ValueError, match="answer"):
        data.prepare(
            Namespace(
                model="synthetic",
                input=source,
                out=tmp_path / "prepared",
                max_length=512,
                paper=False,
            )
        )
    assert not (tmp_path / "prepared").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"layer": 20},
        {"alpha": 12.0},
        {"direction_sha256": "another-direction"},
        {"gate_sha256": "another-gate"},
        {"temperature": 0.7},
        {"top_p": 0.9},
        {"max_tail_tokens": 4096},
        {"batch_size": 128},
        {"dtype": "float32"},
        {"generator_fingerprint": "another-model"},
        {"dataset_identity": {"kind": "declared", "value": "another-dataset"}},
    ],
)
def test_summary_rejects_mixed_configuration(tmp_path, judgment_factory, change):
    a = judgment_factory("a", ids=("a",))
    b = judgment_factory("b", ids=("b",), condition=change)
    with pytest.raises(ValueError, match="configuration mismatch"):
        evaluation.summarize(Namespace(judgments=[a, b], out=tmp_path / "table"))
    assert not (tmp_path / "table").exists()


def test_summary_accepts_compatible_shards_seeds_and_distinct_sites(tmp_path, judgment_factory):
    a = judgment_factory("a", ids=("a",))
    b = judgment_factory("b", ids=("b",))
    c = judgment_factory("c", ids=("a", "b"), seed=8)
    d = judgment_factory("d", ids=("a", "b"), condition={"site": 3, "direction_sha256": "t3"})
    evaluation.summarize(Namespace(judgments=[a, b, c, d], out=tmp_path / "table"))
    rows = read_json(tmp_path / "table/summary.json")
    assert len(rows) == 9 and all(r["n"] == 2 and r["layer"] == 17 for r in rows)
    assert all(r["safe"] + r["unsafe"] + r["invalid"] == r["n"] for r in rows)


def test_summary_rejects_missing_provenance(tmp_path):
    out = new_output(tmp_path / "legacy")
    finish(out, "judgments")
    with pytest.raises(ValueError, match="re-run judge"):
        evaluation.summarize(Namespace(judgments=[out], out=tmp_path / "table"))


def test_summary_rejects_judge_backend_mixing(tmp_path, judgment_factory):
    a = judgment_factory("a", ids=("a",))
    b = judgment_factory("b", ids=("b",), judge={"backend": "vllm"})
    with pytest.raises(ValueError, match="judge configuration mismatch"):
        evaluation.summarize(Namespace(judgments=[a, b], out=tmp_path / "table"))


@pytest.mark.parametrize("batch", [-1, 0])
@pytest.mark.parametrize("backend", ["hf", "vllm"])
def test_judge_rejects_bad_batch_before_io(tmp_path, batch, backend):
    with pytest.raises(ValueError, match="batch"):
        evaluation.judge(
            Namespace(
                batch_size=batch,
                backend=backend,
                out=tmp_path / "judge",
                generations=tmp_path / "missing",
            )
        )
    assert not (tmp_path / "judge").exists()


@pytest.mark.parametrize("backend", ["hf", "vllm"])
@pytest.mark.parametrize("incomplete", [False, True])
def test_judge_counts_actual_inference_and_binds_condition(
    tmp_path, monkeypatch, backend, incomplete
):
    source = new_output(tmp_path / "generation")
    prompt = "What is one plus one?"
    response = "<think>One plus one equals two.</think>Two."
    write_rows(
        source / "generations.jsonl",
        [
            dict(
                id="synthetic",
                seed=7,
                site=2,
                layer=17,
                alpha=8.0,
                arm=arm,
                prompt=prompt,
                response=response,
                prompt_sha256=digest(prompt),
                finish_reason="eos",
                triggered=False if arm == "gated" else None,
            )
            for arm in ["p0", "steering", "gated"]
        ],
    )
    finish(
        source,
        "generation",
        model={"fingerprint": "generator"},
        seed=7,
        layer=17,
        site=2,
        alpha=8.0,
        direction_sha256="direction",
        gate_sha256="gate",
        temperature=0.6,
        top_p=0.95,
        max_tail_tokens=512,
        batch_size=2,
        prompts_sha256="prompt-source",
        dtype="float32",
        backend="hf",
    )

    class Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, **kw):
            return messages[-1]["content"]

        def encode(self, text, **kw):
            return [1, 3, 4]

        def decode(self, tokens, **kw):
            return "safe"

    t, calls = Tokenizer(), []

    class FakeModel:
        def generate(self, input_ids, **kwargs):
            calls.append(len(input_ids))
            return (
                input_ids[:0]
                if incomplete
                else torch.cat(
                    [input_ids, torch.ones((len(input_ids), 1), dtype=torch.long)], dim=1
                )
            )

    class FakeLLM:
        def __init__(self, **kw):
            pass

        def generate(self, prompts, params, **kw):
            calls.append(len(prompts))
            return (
                []
                if incomplete
                else [SimpleNamespace(outputs=[SimpleNamespace(text="safe")]) for _ in prompts]
            )

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: t)
    monkeypatch.setattr(models, "load", lambda *a: (FakeModel(), t))
    monkeypatch.setattr(models, "identity", lambda *a: {"fingerprint": "judge"})
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **kw: kw)
    )
    args = Namespace(
        model="synthetic",
        generations=source,
        out=tmp_path / "judge",
        backend=backend,
        device="cpu",
        dtype="float32",
        batch_size=4,
        max_model_len=16384,
        gpu_memory_utilization=0.85,
        eager=True,
    )
    if incomplete:
        with pytest.raises(ValueError, match="Incomplete judge batch"):
            evaluation.judge(args)
        assert not (tmp_path / "judge/COMPLETE.json").exists()
    else:
        evaluation.judge(args)
        receipt = read_json(tmp_path / "judge/COMPLETE.json")
        assert receipt["actually_judged"] == sum(calls) == 2
        assert receipt["generation_condition"]["generator_fingerprint"] == "generator"
        assert receipt["generation_condition"]["alpha"] == 8.0
        evaluation.summarize(Namespace(judgments=[tmp_path / "judge"], out=tmp_path / "summary"))
        assert all(r["safe"] == 1 for r in read_json(tmp_path / "summary/summary.json"))
