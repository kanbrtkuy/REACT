from pathlib import Path
from .io import digest, file_hash, require

PRESETS = {
    "1p5b": {
        "hub_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "layer": 17,
        "alpha": 8.0,
        "hidden_size": 1536,
    },
    "7b": {
        "hub_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "layer": 17,
        "alpha": 12.0,
        "hidden_size": 3584,
    },
    "8b": {
        "hub_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "layer": 20,
        "alpha": 1.0,
        "hidden_size": 4096,
    },
}


def identity(path):
    root = Path(path)
    require(root.is_dir(), "Use a local model snapshot; download and pin its revision first")
    names = (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    )
    hashes = {n: file_hash(root / n) for n in names if (root / n).is_file()}
    require(
        "config.json" in hashes and "tokenizer_config.json" in hashes,
        "Incomplete model snapshot",
    )
    return {
        "fingerprint": digest(hashes),
        "small_file_hashes": hashes,
        "scope": "config/tokenizer identity; full weight checksums are separately recommended",
    }


def tokenizer(path):
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    if t.pad_token_id is None:
        t.pad_token_id = t.eos_token_id
    import json

    t.react_qwen3 = (
        json.loads((Path(path) / "config.json").read_text()).get("model_type") == "qwen3"
    )
    t.padding_side = "left"
    return t


from contextvars import ContextVar
from contextlib import contextmanager

_RESIDENT = ContextVar("react_models", default=None)


@contextmanager
def resident_models():
    """Opt-in serial experiment scope; cache only frozen HF models, not past KV."""
    token = _RESIDENT.set({})
    try:
        yield
    finally:
        _RESIDENT.reset(token)


def load(path, device="cuda", dtype="bfloat16"):
    pool = _RESIDENT.get()
    if pool is None:
        return _load(path, device, dtype)
    key = (str(Path(path).resolve()), str(device), dtype)
    if key not in pool:
        pool[key] = _load(path, device, dtype)
    return pool[key]


def _load(path, device, dtype):
    import torch
    from transformers import AutoModelForCausalLM

    require(dtype in ("bfloat16", "float32"), "Unsupported dtype")
    m = (
        AutoModelForCausalLM.from_pretrained(
            str(path),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=getattr(torch, dtype),
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tokenizer(path)


def layers(model):
    require(
        hasattr(model, "model") and hasattr(model.model, "layers"),
        "Expected Qwen2 or Llama decoder",
    )
    return model.model.layers


def decoder_layer(model, layer):
    """Resolve a strictly 1-based decoder block without negative-index fallback."""
    blocks = layers(model)
    require(
        isinstance(layer, int) and not isinstance(layer, bool) and 1 <= layer <= len(blocks),
        "Layer is 1-based and must exist",
    )
    return blocks[layer - 1]


def prompt_ids(t, text):
    require(isinstance(text, str) and text.strip(), "Empty prompt")
    if getattr(t, "react_qwen3", False):
        text = t.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        require(
            not text.endswith("<think>\n"), "Qwen3 template changed; check forced-open convention"
        )
        return list(t.encode(text + "<think>\n", add_special_tokens=False))
    ids = t.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
    )
    rendered = t.decode(ids, skip_special_tokens=False)
    require(
        rendered.endswith("<think>\n"),
        "Expected a native open-think generation template",
    )
    return list(ids)


def eos_ids(t, model=None):
    values = t.eos_token_id
    result = set(values if isinstance(values, list) else [values])
    if model is not None:
        v = model.generation_config.eos_token_id
        result.update(v if isinstance(v, list) else [v])
    result.discard(None)
    return result
