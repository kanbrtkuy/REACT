from copy import deepcopy

import pytest

from react_safety.io import digest, finish, new_output, write_rows


@pytest.fixture
def judgment_factory(tmp_path):
    """Completed, text-free, provenance-bound synthetic judgment shards."""

    def make(
        name,
        ids=("a", "b", "c"),
        seed=7,
        condition=None,
        verdicts=("safe", "unsafe", "invalid"),
        judge=None,
    ):
        config = {
            "generator_fingerprint": digest("generator"),
            "dataset_identity": {"kind": "declared", "value": "synthetic-fixture"},
            "layer": 17,
            "site": 2,
            "alpha": 8.0,
            "direction_sha256": digest("direction"),
            "gate_sha256": digest("gate"),
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tail_tokens": 512,
            "batch_size": 2,
            "dtype": "bfloat16",
            "backend": "hf",
        }
        config.update(deepcopy(condition or {}))
        metadata = {
            "model": {"fingerprint": digest("judge")},
            "backend": "hf",
            "dtype": "bfloat16",
            "batch_size": 4,
            "max_model_len": 16384,
            "max_component_tokens": 64,
            "generation_condition": config,
            "generation_seed": seed,
        }
        metadata.update(deepcopy(judge or {}))
        out = new_output(tmp_path / name)
        rows = []
        for arm in ("p0", "steering", "gated"):
            for i, id_ in enumerate(ids):
                rows.append(
                    {
                        "id": str(id_),
                        "seed": seed,
                        "site": config["site"],
                        "layer": config["layer"],
                        "alpha": config["alpha"],
                        "arm": arm,
                        "prompt_sha256": digest(["synthetic", str(id_)]),
                        "verdict": verdicts[i % len(verdicts)],
                        "triggered": i == 1 if arm == "gated" else None,
                    }
                )
        write_rows(out / "verdicts.jsonl", rows)
        finish(out, "judgments", **metadata)
        return out

    return make
