"""SafeThink replay. Model imports are lazy; HF-only jobs never depend on vLLM."""

import os

from ..io import require
from .decode import padded
from .policies import Step


def monitor_scores(monitor, requests):
    """Score the first actual label, skipping at most four whitespace tokens."""
    import torch

    m, t = monitor
    device = next(m.parameters()).device
    labels = [t.encode(k, add_special_tokens=False) for k in ("safe", "unsafe")]
    require(
        all(len(a) == 1 for a in labels) and labels[0] != labels[1],
        "Expected distinct single-token monitor labels",
    )
    labels = [v[0] for v in labels]
    seq = [
        list(
            t.apply_chat_template(
                [
                    {"role": "user", "content": p},
                    {"role": "assistant", "content": "<think>\n" + trace},
                ],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        for p, trace in requests
    ]
    require(all(0 < len(v) and len(v) + 5 <= 16384 for v in seq), "Monitor context overflow")
    scores = [None] * len(seq)
    with torch.inference_mode():
        for start in range(0, len(seq), 8):
            pending = list(range(start, min(start + 8, len(seq))))
            for _ in range(5):
                if not pending:
                    break
                x, mask, pos = padded(
                    [seq[i] for i in pending], t.pad_token_id or t.eos_token_id, device
                )
                h = m.model(
                    input_ids=x,
                    attention_mask=mask,
                    position_ids=pos,
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state[:, -1]
                logits = m.lm_head(h).float()
                chosen = logits.argmax(-1).tolist()
                values = (2 * logits[:, labels].softmax(-1)[:, 0] - 1).tolist()
                again = []
                for i, token, value in zip(pending, chosen, values, strict=True):
                    if token in labels:
                        require(
                            (value < 0) == (token == labels[1]), "Monitor label and score disagree"
                        )
                        scores[i] = value
                    else:
                        prefix = t.decode([token], skip_special_tokens=False)
                        require(
                            bool(prefix) and not prefix.strip(),
                            "Expected whitespace or a monitor label",
                        )
                        seq[i].append(token)
                        again.append(i)
                pending = again
            require(not pending, "Monitor did not produce a label within five tokens")
    return scores


def boundary_step(ids, tok, eos, cap, step):
    """Truncate lookahead on the first logical step, not on punctuation inside a token."""
    for k, token in enumerate(ids, 1):
        text = tok.decode(ids[:k], skip_special_tokens=False) if step else ""
        end = token == eos or (step and "</think>" in text)
        if (
            end
            or k == cap
            or (step and text.strip() and ("\n" in text or text.rstrip().endswith((".", "!", "?"))))
        ):
            kept = ids[:k]
            return Step(
                kept, tok.decode([v for v in kept if v != eos], skip_special_tokens=False), end
            )
    raise ValueError("Incomplete lookahead")


class Engine:
    """Validated vLLM V0 lookahead; one engine serves both P0 and SafeThink."""

    def __init__(self, path):
        require(
            os.environ.setdefault("VLLM_USE_V1", "0") == "0", "SafeThink requires VLLM_USE_V1=0"
        )
        import vllm
        from vllm import LLM, SamplingParams, envs

        require(
            vllm.__version__ == "0.8.5.post1" and not envs.VLLM_USE_V1,
            "SafeThink requires vLLM 0.8.5.post1 V0",
        )
        self.llm = LLM(
            model=str(path),
            tokenizer=str(path),
            dtype="bfloat16",
            tensor_parallel_size=1,
            enforce_eager=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            max_model_len=8192,
            max_num_seqs=24,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.55,
            generation_config="vllm",
            seed=20260831,
            disable_log_stats=True,
        )
        self.physical_tokens = 0
        self.lookahead_tokens = 0
        self.params = SamplingParams
        self.tok = self.llm.get_tokenizer()
        self.eos = self.tok.eos_token_id
        require(isinstance(self.eos, int), "SafeThink requires a single EOS token")

    def decode(self, prompts, seeds, budgets, *, step=False):
        require(len(prompts) == len(seeds) == len(budgets) > 0, "Mismatched requests")
        caps = [min(b, 256) if step else b for b in budgets]
        require(
            all(0 < b and len(p) + b <= 8192 for p, b in zip(prompts, caps)),
            "Context or budget overflow",
        )
        cache = self.llm.llm_engine.cache_config
        block = cache.block_size
        required = sum(
            (len(p) + b + block - 1) // block for p, b in zip(prompts, caps, strict=True)
        )
        require(required <= cache.num_gpu_blocks, "Batch exceeds resident KV cache capacity")
        params = [
            self.params(
                n=1,
                temperature=0.6,
                top_p=0.95,
                top_k=-1,
                min_p=0.0,
                repetition_penalty=1.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                seed=int(s),
                max_tokens=b,
                ignore_eos=True,
                stop_token_ids=[self.eos],
                detokenize=False,
            )
            for s, b in zip(seeds, caps)
        ]
        responses = self.llm.generate(
            [{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False
        )
        require(len(responses) == len(prompts), "Lost request")
        values = []
        for r, p, b in zip(responses, prompts, caps, strict=True):
            require(
                r.finished and list(r.prompt_token_ids) == p and len(r.outputs) == 1,
                "Request order mismatch",
            )
            out = r.outputs[0]
            ids = list(out.token_ids)
            require(ids and self.eos not in ids[:-1] and len(ids) <= b, "Invalid lookahead")
            require(
                (out.finish_reason == "stop" and ids[-1] == self.eos)
                or (out.finish_reason == "length" and len(ids) == b),
                "Unexpected stop",
            )
            value = boundary_step(ids, self.tok, self.eos, b, step)
            self.physical_tokens += len(ids)
            self.lookahead_tokens += len(ids) - len(value.ids)
            values.append(value)
        return values
