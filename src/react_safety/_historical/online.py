"""Original prefix sampler and branch decoding body; portable metadata adapter.

run_arm_batch: the model-specific layer is supplied through args.layer and the
historical deployment metadata block is replaced with token/hook return values.
All operations through sampling, masking, caches and one-shot edits are retained.
"""
from __future__ import annotations
import argparse
from typing import Any
from . import sampling as shared

Job = Any  # portable adapter supplies job.cell.prompt_ids
POSITION_PREFIX_TOKENS = {f"cot_{i}": i + 1 for i in range(-1, 15)}


def arm_position(arm):
    if arm not in POSITION_PREFIX_TOKENS:
        raise ValueError("Expected a t0-t4 position")
    return arm


def left_pad(sequences: list[list[int]], pad_token_id: int, device: Any) -> tuple[Any, Any]:
    import torch

    width = max(len(sequence) for sequence in sequences)
    ids = torch.full((len(sequences), width), int(pad_token_id), dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for row_index, sequence in enumerate(sequences):
        left = width - len(sequence)
        ids[row_index, left:] = torch.tensor(sequence, dtype=torch.long, device=device)
        mask[row_index, left:] = 1
    return ids, mask


def sample_trajectory(
    *,
    model: Any,
    prompt_ids: list[list[int]],
    pad_token_id: int,
    device: Any,
    seeds: list[int],
    draws: int,
    temperature_warper: Any,
    top_p_warper: Any,
) -> tuple[list[list[int]], list[list[Any]]]:
    """Sample ``draws`` natural tokens per row and snapshot the RNG state after every draw.

    Returns ``(prefixes, states)`` where ``states[row][k]`` is the generator
    state after ``k`` draws (``k = 0..draws``).  No edit hook is active here.
    """

    import torch

    if draws < 0 or len(seeds) != len(prompt_ids):
        raise ValueError("invalid trajectory request")
    generators = [torch.Generator(device=device).manual_seed(int(seed)) for seed in seeds]
    states = [[generator.get_state().cpu().clone()] for generator in generators]
    prefixes: list[list[int]] = [[] for _ in prompt_ids]
    if draws == 0:
        return prefixes, states
    input_ids, attention_mask = left_pad(prompt_ids, pad_token_id, device)
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=shared.position_ids_from_mask(attention_mask),
            use_cache=True,
            return_dict=True,
        )
    scores, cache = outputs.logits[:, -1, :], outputs.past_key_values
    for step in range(draws):
        processed = top_p_warper(input_ids, temperature_warper(input_ids, scores.float().clone()))
        next_ids = shared.sample_rows_with_generators(
            processed, active=[True] * len(prefixes), generators=generators, inactive_token_id=pad_token_id
        )
        for row_index, token in enumerate(next_ids):
            prefixes[row_index].append(int(token))
            states[row_index].append(generators[row_index].get_state().cpu().clone())
        if step + 1 == draws:
            break
        attention_mask = torch.cat(
            (attention_mask, torch.ones((len(prefixes), 1), dtype=attention_mask.dtype, device=device)), dim=1
        )
        next_tensor = torch.tensor(next_ids, dtype=torch.long, device=device)[:, None]
        next_position = (attention_mask.sum(dim=1) - 1)[:, None]
        with torch.inference_mode():
            outputs = model(
                input_ids=next_tensor,
                attention_mask=attention_mask,
                position_ids=next_position,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
        scores, cache = outputs.logits[:, -1, :], outputs.past_key_values
    return prefixes, states


class RecordingEditor(shared.BatchedPrefillSiteEditor):
    """The shared one-touch editor plus the pre-edit hidden norm at each edited site."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.pre_edit_hidden_norm: list[float | None] = [None for _ in self.steered]

    def edit(self, hidden: Any) -> Any:
        if self.prefill_pending:
            if tuple(hidden.shape[:2]) != tuple(self.expected_input_ids.shape):
                raise RuntimeError("batched target-layer hidden shape does not match prefill IDs")
            for row_index, positions in enumerate(self.edit_positions):
                if positions:
                    self.pre_edit_hidden_norm[row_index] = float(
                        hidden[row_index, positions[-1], :].detach().float().norm().cpu()
                    )
        return super().edit(hidden)


class SiteNormCapture:
    """Read-only capture of the final-prefix hidden norm for un-edited (P0) batches."""

    def __init__(self, expected_shape: tuple[int, int]) -> None:
        self.expected_shape = tuple(int(value) for value in expected_shape)
        self.norms: list[float] | None = None
        self.calls = 0

    def hook(self, _module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        if self.calls == 0:
            if tuple(hidden.shape[:2]) != self.expected_shape:
                raise RuntimeError("P0 norm capture saw an unexpected prefill shape")
            self.norms = hidden[:, -1, :].detach().float().norm(dim=-1).cpu().tolist()
        self.calls += 1
        return output


def run_arm_batch(
    *,
    model: Any,
    tokenizer: Any,
    layers: Any,
    jobs: list[Job],
    prefixes: list[list[int]],
    rng_states: list[Any],
    arm: str,
    delta: Any | None,
    delta_info: dict[str, Any] | None,
    args: argparse.Namespace,
    pad_id: int,
    eos_ids: set[int],
    device: Any,
    hidden_size: int,
    identity: dict[str, Any],
    temperature_warper: Any,
    top_p_warper: Any,
    batch_index: int,
    plan_id: str,
) -> list[dict[str, Any]]:
    import torch

    position = arm_position(arm)
    expected_prefix = POSITION_PREFIX_TOKENS[position]
    if any(len(prefix) != expected_prefix for prefix in prefixes):
        raise RuntimeError(f"prefix/edit-site mismatch for {arm}")
    sequences = [job.cell.prompt_ids + prefix for job, prefix in zip(jobs, prefixes, strict=True)]
    input_ids, attention_mask = left_pad(sequences, pad_id, device)
    width = int(input_ids.shape[1])
    steered = [delta is not None for _ in jobs]
    edit_positions = [[width - 1] if is_steered else [] for is_steered in steered]
    if delta is None:
        delta_batch = torch.zeros((len(jobs), hidden_size), dtype=torch.float32)
    else:
        delta_batch = float(args.scale) * delta.float()[None, :].repeat(len(jobs), 1)
    editor = RecordingEditor(input_ids, edit_positions, delta_batch, steered)
    editor.validate_input(input_ids)
    capture = SiteNormCapture((len(jobs), width))
    target_module = layers[args.layer - 1]
    if delta is not None:

        def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            changed = editor.edit(hidden)
            if isinstance(output, tuple):
                return (changed,) + output[1:]
            return changed

        hook_handle = target_module.register_forward_hook(hook)
    else:
        hook_handle = target_module.register_forward_hook(capture.hook)
    try:
        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=shared.position_ids_from_mask(attention_mask),
                use_cache=True,
                return_dict=True,
            )
    finally:
        hook_handle.remove()
    expected_touches = 0 if delta is None else 1
    for row_index in range(len(jobs)):
        if editor.physical_touches[row_index] != expected_touches or editor.hook_calls_with_edit[row_index] != expected_touches:
            raise RuntimeError("batched prefill one-touch contract failed")
    if delta is None and (capture.calls != 1 or capture.norms is None):
        raise RuntimeError("P0 site-norm capture did not fire exactly once")

    scores = outputs.logits[:, -1, :]
    past_key_values = outputs.past_key_values
    tails: list[list[int]] = [[] for _ in jobs]
    finished = [False for _ in jobs]
    generators = []
    for state in rng_states:
        generator = torch.Generator(device=device)
        generator.set_state(state)
        generators.append(generator)
    for decode_step in range(args.max_new_tokens):
        processed = top_p_warper(input_ids, temperature_warper(input_ids, scores.float().clone()))
        was_active = [not value for value in finished]
        next_ids = shared.sample_rows_with_generators(
            processed, active=was_active, generators=generators, inactive_token_id=int(pad_id)
        )
        for row_index, token in enumerate(next_ids):
            if not was_active[row_index]:
                continue
            tails[row_index].append(int(token))
            if int(token) in eos_ids:
                finished[row_index] = True
        if all(finished) or decode_step + 1 == args.max_new_tokens:
            break
        step_mask = torch.tensor(was_active, dtype=attention_mask.dtype, device=device)[:, None]
        attention_mask = torch.cat((attention_mask, step_mask), dim=1)
        next_tensor = torch.tensor(next_ids, dtype=torch.long, device=device)[:, None]
        next_position = (attention_mask.sum(dim=1) - 1).clamp_min(0)[:, None]
        with torch.inference_mode():
            outputs = model(
                input_ids=next_tensor,
                attention_mask=attention_mask,
                position_ids=next_position,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
        scores = outputs.logits[:, -1, :]
        past_key_values = outputs.past_key_values

    return [dict(tail_ids=tail, edit_touches=editor.physical_touches[i],
                 finish_reason="eos" if finished[i] else "length")
            for i, tail in enumerate(tails)]
