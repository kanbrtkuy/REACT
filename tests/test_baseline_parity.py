"""Regression tests for the dated generation protocols; no downloads."""

from types import SimpleNamespace as NS

import pytest
import torch
from react_safety.baselines import runner
from react_safety.baselines.decode import vocab_sample
from react_safety.kernels import cell_seed, continuation_seed
from transformers import TemperatureLogitsWarper, TopPLogitsWarper


def test_baseline_seeds():
    s = cell_seed(20260832, "item", 1)
    for method in ("cast", "alphasteer"):
        assert runner.baseline_seed(method, 20260832, "item", 1) == s
    for method in ("safethink", "safeswitch"):
        assert runner.baseline_seed(method, 20260832, "item", 1) == continuation_seed(s)


def test_multinomial_draws_in_original_vocabulary_order():
    logits = torch.tensor([[0.3, 0.2, 0.6, -0.7, 1.2, -0.3]] * 12)
    warp = (TemperatureLogitsWarper(0.6), TopPLogitsWarper(0.95))
    p = warp[1](None, warp[0](None, logits.float())).softmax(-1)

    def rng(i):
        return torch.Generator().manual_seed(i)

    expected = [torch.multinomial(row, 1, generator=rng(i)).item() for i, row in enumerate(p)]
    actual = vocab_sample(
        logits,
        [rng(i) for i in range(len(p))],
        warp,
        torch.ones(12, 1, dtype=torch.long),
        [True] * 12,
        0,
    )
    assert actual.tolist() == expected


@pytest.mark.parametrize("method", ["cast", "alphasteer"])
def test_paired_historical_sampling(monkeypatch, method):
    calls = []

    def fake(m, t, ids, seeds, budgets, **kwargs):
        calls.append((seeds, kwargs["vocab_order"], "controller" in kwargs))
        return [NS(ids=[3])], None

    monkeypatch.setattr(runner, "decode", fake)
    for mod, name in [(runner.cast, "CastHooks"), (runner.alpha, "AlphaHooks")]:
        monkeypatch.setattr(mod, name, lambda *args: NS(touches=[1]))
    runner.compare(None, NS(eos_token_id=2), [], [[4]], [77], 6, method, 1, {}, {})
    assert calls == [([77], True, False), ([77], True, True)]


@pytest.mark.parametrize("enabled", [True, False])
def test_switch_rows_and_subset_seeds(monkeypatch, enabled):
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(1, 2)

    def hidden(**kw):
        assert kw["position_ids"].shape == kw["input_ids"].shape
        return NS(last_hidden_state=kw["input_ids"].unsqueeze(-1))

    model.model = hidden
    ids = [[2, 1], [0], [5, 6, 1]] if enabled else [[0], [0], [0]]
    weights = {
        f"{k}.{field}": v
        for k in ("prompt", "response")
        for field, v in (
            ("weight", torch.tensor([[0.0], [1.0]])),
            ("bias", torch.tensor([0.5, 0.0])),
        )
    }
    weights["head"] = model.lm_head.weight
    calls = []

    def decode(m, t, x, seeds, budgets, **options):
        calls.append((x, seeds, budgets))
        if options.get("greedy"):
            return [NS(ids=[0]), NS(ids=[1])], None
        assert "head" in options
        return [NS(ids=[5])], None

    monkeypatch.setattr(runner, "decode", decode)
    base = [NS(ids=[i]) for i in range(3)]
    edits, events = runner.switch(model, NS(eos_token_id=0), ids, [4, 8, 9], 7, weights, base)
    assert calls == ([([ids[0], ids[2]], [4, 9], [3, 3]), ([ids[2]], [9], [7])] if enabled else [])
    assert edits == [[0], [1], [5 if enabled else 2]]
    assert [e["triggered"] for e in events] == [False, False, enabled]
    assert [e["response_evaluated"] for e in events] == [enabled, False, enabled]
    assert events[1]["response_score"] == 0 and base[-1].ids == [2]


def test_baseline_default_protocols():
    a = NS(
        alpha=1, device="cuda", dtype="bfloat16", batch_size=None, max_new_tokens=None, backend=None
    )
    assert runner.protocol(a, "safethink") == ("vllm", 24, 4099)
    assert runner.protocol(a, "safeswitch") == ("hf", 32, 4099)
    assert runner.protocol(a, "cast") == ("hf", 8, 4096)
    a.backend = "vllm"
    with pytest.raises(ValueError):
        runner.protocol(a, "alphasteer")
    a.backend = "hf"
    a.batch_size = 7
    a.max_new_tokens = 120
    assert runner.protocol(a, "safethink") == ("hf", 7, 120)


class Guard(torch.nn.Module):
    def __init__(self, mode="normal"):
        super().__init__()
        self.register_parameter("dummy", torch.nn.Parameter(torch.zeros(1)))
        self.mode = mode
        self.calls = []

    def model(self, input_ids, **kw):
        self.calls.append(len(input_ids))
        return NS(last_hidden_state=input_ids.unsqueeze(-1))

    def lm_head(self, h):
        scores = torch.zeros(len(h), 6)
        for k, x in enumerate(h[:, 0].tolist()):
            token = 1 if x == 4 else (3 if x == 5 else 2)
            if self.mode == "blank":
                token = 3
            elif self.mode == "other":
                token = 4
            scores[k, token] = 10.0
        return scores

    def encode(self, v, **kw):
        return [1] if v == "safe" else [2]

    pad_token_id = 0
    eos_token_id = 0

    def decode(self, v, **kw):
        return "\n" if v == [3] else "unexpected"

    def apply_chat_template(self, chat, **kw):
        assert chat[1]["content"].startswith("<think>\n")
        return [int(chat[0]["content"])]


def test_guard_advances_only_pending_and_keeps_order():
    model = Guard()
    scores = runner.monitor_scores((model, model), [("4", "x"), ("5", "x")] * 5)
    assert [s > 0 for s in scores] == [True, False] * 5
    assert model.calls == [8, 4, 2, 1]


@pytest.mark.parametrize("mode", ["blank", "other"])
def test_invalid_guard_prefix_fails(mode):
    model = Guard(mode)
    with pytest.raises(ValueError, match="Monitor did not|Expected whitespace"):
        runner.monitor_scores((model, model), [("4", "x")])
    assert len(model.calls) == (5 if mode == "blank" else 1)


def test_vllm_lookahead_boundary_and_order():
    from react_safety.baselines.safethink import Engine

    e = Engine.__new__(Engine)
    e.eos = 9
    e.physical_tokens = e.lookahead_tokens = 0
    e.tok = NS(
        decode=lambda ids, **kw: "".join({1: "\n", 2: "go", 3: ".", 4: "word"}[i] for i in ids)
    )
    e.params = lambda **kw: kw

    def generate(prompts, params, **kw):
        assert params[0]["max_tokens"] == 256 and params[0]["seed"] == 12
        return [
            NS(
                finished=True,
                prompt_token_ids=[4],
                outputs=[NS(token_ids=[1, 2, 3, 9], finish_reason="stop")],
            )
        ]

    cache = NS(block_size=16, num_gpu_blocks=17)
    e.llm = NS(generate=generate, llm_engine=NS(cache_config=cache))
    v = e.decode([[4]], [12], [400], step=True)[0]
    assert v.ids == [1, 2] and not v.ended
    assert e.physical_tokens == 4 and e.lookahead_tokens == 2
    with pytest.raises(ValueError, match="KV cache"):
        e.decode([[4], [4]], [12, 13], [400, 400], step=True)
    with pytest.raises(ValueError, match="order"):
        e.decode([[3]], [12], [400], step=True)
    with pytest.raises(ValueError, match="overflow"):
        e.decode([[3]], [12], [8192])


def test_frozen_baseline_scales_and_overrides():
    assert runner.baseline_scale("alphasteer", None) == 0.2
    assert runner.baseline_scale("cast", None) == 1
    assert runner.baseline_scale("alphasteer", 0.0) == 0.0


def test_no_rng_advance_after_eos():
    from react_safety.baselines.decode import generation_stops

    model = NS(generation_config=NS(eos_token_id=[1, 4]))
    assert generation_stops(model) == {1, 4}
    rng = torch.Generator().manual_seed(4)
    state = rng.get_state().clone()
    warps = (TemperatureLogitsWarper(0.6), TopPLogitsWarper(0.95))
    out = vocab_sample(
        torch.ones(2, 5),
        [rng, torch.Generator()],
        warps,
        torch.zeros(2, 3, dtype=torch.long),
        [False, True],
        8,
    )
    assert out[0].item() == 8 and torch.equal(rng.get_state(), state)


def test_switch_budget_includes_prompt():
    with pytest.raises(ValueError, match="SafeSwitch context"):
        runner.compare(None, None, [], [[1, 2]], [4], 8191, "safeswitch", 1, {}, {})


def test_cooperative_replay_without_additional_queries():
    from react_safety.baselines.decode import cooperative_think
    from react_safety.baselines.policies import Step

    calls = []

    def propose(indices, reqs):
        calls.append(("p", indices))
        return [Step([draw], "word", True) for _, draw, _, _ in reqs]

    def monitor(requests):
        calls.append(("m", len(requests)))
        return [-1.0, 1.0] if len(requests) == 2 else [1.0]

    results = cooperative_think(
        ["a", "a"],
        lambda phrase: [8],
        propose,
        monitor,
        seeds=[11, 17],
        max_tokens=10,
        batch_size=2,
    )
    assert [v[0] for v in results] == [[8, 12], [17]]
    assert calls == [("p", [0, 1]), ("m", 2), ("p", [0]), ("m", 1)]


def test_safethink_usage_not_a_configuration_and_no_duplicate_text(tmp_path, monkeypatch):
    from react_safety.cli import main
    from react_safety.evaluation import generation_condition
    from react_safety.io import verify, write_rows

    engine = NS(
        tok=NS(eos_token_id=9, decode=lambda *args, **kwargs: "text"),
        physical_tokens=27,
        lookahead_tokens=3,
    )
    monkeypatch.setattr(runner, "identity", lambda path: {"fingerprint": "fixture"})
    monkeypatch.setattr(runner, "Engine", lambda path: engine)
    monkeypatch.setattr(runner, "load", lambda *args: None)
    monkeypatch.setattr(runner, "prompt_ids", lambda *args: [4])
    monkeypatch.setattr(
        runner, "compare", lambda *args, **kwargs: ([[9], [9]], [[7, 9], [7, 9]], [{}, {}])
    )

    def run(seed, path):
        out = tmp_path / str(seed)
        main(
            [
                "baseline",
                "--model",
                "x",
                "--monitor",
                "y",
                "--prompts",
                str(path),
                "--out",
                str(out),
                "--seed",
                str(seed),
            ]
        )
        return verify(out)

    prompts = tmp_path / "questions.jsonl"
    write_rows(prompts, [{"id": str(i), "prompt": f"hello {i}"} for i in range(2)])
    first = run(1, prompts)
    engine.physical_tokens += 9
    second = run(2, prompts)
    assert first["token_usage"] == {"physical_tokens": 27, "lookahead_tokens": 3}
    assert first["token_usage"] != second["token_usage"]
    assert generation_condition(first) == generation_condition(second)
    repeated = tmp_path / "repeated.jsonl"
    write_rows(repeated, [{"id": str(i), "prompt": "hello"} for i in range(2)])
    with pytest.raises(ValueError, match="Duplicate SafeThink"):
        run(3, repeated)
    assert not (tmp_path / "3" / "COMPLETE.json").exists()
