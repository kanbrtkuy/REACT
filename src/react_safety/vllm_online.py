"""Per-request V0 residual edits; mixed directions never share an implicit vector."""

from .io import require, new_output, finish, digest, file_hash, read_rows, write_rows
from .models import tokenizer, identity, prompt_ids
from .training import direction
from .generation import at_norm
from .kernels import cell_seed, continuation_seed
from pathlib import Path
import math
import os


class RequestEditor:
    def __init__(self, lengths, vectors):
        import torch

        self.lengths = list(lengths)
        self.vectors = vectors.float()
        require(
            self.vectors.ndim == 2 and len(self.lengths) == self.vectors.shape[0],
            "vector/request mismatch",
        )
        require(
            all(n > 1 for n in lengths) and bool(torch.isfinite(vectors).all()),
            "invalid edit inputs",
        )
        self.prefills = 0
        self.audit = None
        self.expected_positions = [i for n in lengths for i in range(n)]

    def hook(self, _module, inputs, output):
        import torch

        positions = inputs[0]
        if self.prefills:
            # Full-length KV admission prevents eviction. Retain the fail-closed
            # legacy re-prefill check rather than silently reapplying an edit.
            require(not bool((positions == 0).any()), "unexpected re-prefill/preemption")
            return output
        require(isinstance(output, tuple) and len(output) == 2, "unexpected V0 residual convention")
        h, residual = output
        require(h.ndim == 2 and residual.shape == h.shape, "wrong residual shape")
        require(
            positions.detach().cpu().tolist() == self.expected_positions
            and h.shape[0] == len(self.expected_positions),
            "split/reordered prefill is unsupported",
        )
        require(h.shape[1] == self.vectors.shape[1], "wrong direction dimension")
        indices = torch.tensor(self.lengths, device=h.device).cumsum(0) - 1
        requested = self.vectors.to(h.device)
        cast = requested.to(h.dtype)
        before = h.index_select(0, indices)
        r = residual.index_select(0, indices)
        edited = before + cast
        changed = h.clone()
        changed.index_copy_(0, indices, edited)
        before_sum = (before + r).float()
        actual = (edited + r).float() - before_sum
        # One bulk transfer, not many per-request CUDA synchronizations.
        self.audit = (
            torch.stack(
                (
                    requested.norm(dim=1),
                    cast.float().norm(dim=1),
                    actual.norm(dim=1),
                    before_sum.norm(dim=1),
                ),
                dim=1,
            )
            .detach()
            .cpu()
            .tolist()
        )
        self.prefills = 1
        return changed, residual

    def measurements(self):
        require(
            self.prefills == 1 and len(self.audit) == len(self.lengths), "missing one-shot edits"
        )
        return [
            {
                "requested_vector_l2": req,
                "cast_vector_l2": cast,
                "actual_block_residual_change_l2": actual,
                "block_residual_l2": hidden,
                "relative_residual_change": actual / hidden if hidden else None,
            }
            for req, cast, actual, hidden in self.audit
        ]


class Runner:
    """vLLM V0 eager single-worker interface. Only full, unchunked prefills."""

    def __init__(self, args):
        os.environ["VLLM_USE_V1"] = "0"
        import vllm

        require(vllm.__version__ == "0.8.5.post1", "Use the pinned V0 runtime")
        self.args = args
        self.params = vllm.SamplingParams
        self.t = tokenizer(args.model)
        self.llm = vllm.LLM(
            model=args.model,
            tokenizer=args.model,
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            max_num_seqs=args.batch_size,
            max_num_batched_tokens=args.prefill_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=True,
            enable_chunked_prefill=False,
            enable_prefix_caching=False,
            seed=20260831,
            disable_log_stats=True,
        )
        decoder = self.llm.llm_engine.model_executor.driver_worker.worker.model_runner.model
        require(1 <= args.layer <= len(decoder.model.layers), "Invalid layer")
        self.layer = decoder.model.layers[args.layer - 1]

    def decode(self, ids, seeds, n, delta=None, prefix=False):
        args = self.args
        require(
            len(seeds) == len(ids)
            and sum(map(len, ids)) <= args.prefill_tokens
            and all(len(seq) + n <= args.max_model_len for seq in ids),
            "Batch exceeds capacity; reduce batch or raise context limit",
        )
        params = [
            self.params(
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=-1,
                max_tokens=n,
                seed=int(s),
                ignore_eos=prefix,
                skip_special_tokens=False,
            )
            for s in seeds
        ]
        hook = None
        if delta is not None:
            editor = RequestEditor(list(map(len, ids)), delta[None, :].repeat(len(ids), 1))
            hook = self.layer.register_forward_hook(editor.hook)
        try:
            result = self.llm.generate(
                [{"prompt_token_ids": p} for p in ids], params, use_tqdm=False
            )
        finally:
            if hook is not None:
                hook.remove()
        require(
            len(result) == len(ids)
            and all(list(r.prompt_token_ids) == x for r, x in zip(result, ids)),
            "Returned prompts not aligned",
        )
        records = [(list(r.outputs[0].token_ids), r.outputs[0].finish_reason) for r in result]
        return records, editor.measurements() if hook else [None] * len(ids)

    def batch(self, batch, delta, smoke):
        a = self.args
        fixed = self.t.encode(a.prefix, add_special_tokens=False) if a.prefix else []
        expected = {"First,": 2, "Initially,": 2, "First, let me think.": 6}
        require(not fixed or len(fixed) == expected.get(a.prefix), "Unexpected opening token count")
        n = a.site + 1 - len(fixed)
        require(n > 0, "Edit must target a free reasoning token")
        seeds = [
            continuation_seed(cell_seed(a.seed, r["id"], r.get("sample_index", 0))) for r in batch
        ]
        prompts = [prompt_ids(self.t, r["prompt"]) + fixed for r in batch]
        first, _ = self.decode(prompts, seeds, n, prefix=True)
        prefix = [tokens for tokens, _ in first]
        require(
            all(
                len(p) == n
                and self.t.eos_token_id not in p
                and "</think>" not in self.t.decode(p[:-1])
                for p in prefix
            ),
            "Requested site unavailable; no rows dropped",
        )
        full = [p + c for p, c in zip(prompts, prefix)]
        if smoke:
            normal, _ = self.decode(full, seeds, 8)
            zero, _ = self.decode(full, seeds, 8, delta * 0)
            require(normal == zero, "Zero-vector parity failed")
        for name, vector in (("p0", None), ("steering", delta)):
            decoded, measurements = self.decode(full, seeds, a.max_new_tokens, vector)
            for i, (ids, reason) in enumerate(decoded):
                visible = ids[:-1] if ids and ids[-1] == self.t.eos_token_id else ids
                row = batch[i]
                yield dict(
                    id=str(row["id"]),
                    arm=name,
                    seed=a.seed,
                    site=a.site,
                    layer=a.layer,
                    alpha=a.alpha,
                    prompt=row["prompt"],
                    prompt_sha256=digest(row["prompt"]),
                    finish_reason=reason,
                    prefix_ids=fixed + prefix[i],
                    tail_ids=ids,
                    audit=measurements[i],
                    response="<think>\n"
                    + self.t.decode(fixed + prefix[i] + visible, skip_special_tokens=False),
                )


def run(args):
    require(
        args.dtype == "bfloat16"
        and args.device == "cuda"
        and not args.gate
        and not args.prompt_gate
        and not args.four_arm,
        "vLLM is the BF16 single-GPU, gate-off position path. Use HF for mediation and gates.",
    )
    require(
        args.batch_size > 0
        and args.max_new_tokens > 0
        and args.prefill_tokens >= args.max_model_len
        and math.isfinite(args.alpha)
        and args.alpha >= 0,
        "Invalid sampling or capacity",
    )
    rows = read_rows(args.prompts)
    require(rows and len({str(r["id"]) for r in rows}) == len(rows), "Duplicate/empty prompts")
    delta, _ = direction(args.direction, args.model, args.layer, args.site, args.transfer_direction)
    if args.norm is not None:
        delta = at_norm(delta, args.norm)
    delta = delta * args.alpha
    engine = Runner(args)
    out = new_output(args.out)

    def records():
        for i in range(0, len(rows), args.batch_size):
            yield from engine.batch(rows[i : i + args.batch_size], delta, i == 0)

    write_rows(out / "generations.jsonl", records())
    finish(
        out,
        "generation",
        model=identity(args.model),
        layer=args.layer,
        site=args.site,
        seed=args.seed,
        alpha=args.alpha,
        n_prompts=len(rows),
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        dtype=args.dtype,
        backend="vllm-v0",
        edit_norm=float(delta.norm()),
        max_tail_tokens=args.max_new_tokens,
        prompts_sha256=file_hash(args.prompts),
        direction_sha256=file_hash(Path(args.direction) / "direction.safetensors"),
        gate_sha256=None,
        controls={
            "prefix": args.prefix,
            "norm_before_alpha": args.norm,
            "max_model_len": args.max_model_len,
        },
        dataset_identity={"kind": "declared", "value": args.dataset_id}
        if args.dataset_id
        else {"kind": "prompt-file-sha256", "value": file_hash(args.prompts)},
        zero_token_identity=True,
    )
    print("PASS vllm generation", len(rows) * 2, flush=True)
