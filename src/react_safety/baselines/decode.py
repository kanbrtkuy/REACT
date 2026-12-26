"""Batched HF decoding with request-local RNG and cooperative SafeThink steps.

Each HF pair must use the same sampling protocol, including its P0.
GPU batch size is frozen before evaluation. No OOM-driven partial replay.
"""

from ..io import require
from .policies import Step, think_requests


def padded(sequences, pad, device):
    import torch

    width = max(map(len, sequences))
    b = len(sequences)
    ids = torch.full((b, width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(sequences):
        ids[i, -len(row) :] = torch.tensor(row, device=device)
        mask[i, -len(row) :] = 1
    positions = mask.cumsum(-1) - 1
    positions.masked_fill_(mask == 0, 0)
    return ids, mask, positions


def generation_stops(model):
    """September runs took their stop set from the model generation config."""
    tokens = model.generation_config.eos_token_id
    stops = set(tokens if isinstance(tokens, (tuple, list)) else [tokens])
    require(stops and all(isinstance(i, int) for i in stops), "Missing model EOS IDs")
    return stops


def vocab_sample(logits, generators, warpers, ids, active, pad):
    """September baseline RNG draws from vocabulary indices, not rank indices."""
    import torch

    temperature, top_p = warpers
    probs = top_p(ids, temperature(ids, logits.float())).softmax(-1)
    filler = ids.new_tensor(pad)
    return torch.stack(
        [
            torch.multinomial(row, 1, generator=g).squeeze(0) if on else filler
            for row, g, on in zip(probs, generators, active, strict=True)
        ]
    )


def sample(logits, generators, *, greedy=False):
    import torch

    if greedy:
        return logits.argmax(-1)
    scores = logits.float() / 0.6
    ordered, indices = scores.sort(descending=True, dim=-1)
    remove = ordered.softmax(-1).cumsum(-1) > 0.95
    remove[:, 1:] = remove[:, :-1].clone()
    remove[:, 0] = False
    ordered.masked_fill_(remove, float("-inf"))
    probs = ordered.softmax(-1)
    return torch.stack(
        [
            indices[i, torch.multinomial(probs[i], 1, generator=g).squeeze(0)]
            for i, g in enumerate(generators)
        ]
    )


class BatchGate:
    def __init__(self, target, delta, gate, active):
        self.target, self.delta, self.gate, self.active = target, delta, gate, active
        self.cursor = 0
        self.audits = [
            {"readouts": 0, "edit_touches": 0, "gate_trigger": False, "gate_score": None}
            for _ in active
        ]

    def hook(self, module, inputs, output):
        import torch

        h = output[0] if isinstance(output, tuple) else output
        width = h.shape[1]
        before = self.cursor
        self.cursor += width
        require(before == 0 or width == 1, "unexpected batched HF cache reset")
        if not before <= self.target < self.cursor:
            return output
        k = self.target - before
        changed = h.clone()
        for i, active in enumerate(self.active):
            if not active:
                continue
            a = self.audits[i]
            require(a["readouts"] == 0, "duplicate batched gate readout")
            score = float(
                (h[i, k].float() - self.gate["center"].to(h.device).float())
                @ self.gate["direction"].to(h.device).float()
            )
            require(bool(torch.isfinite(torch.tensor(score))), "nonfinite gate score")
            trigger = score >= self.gate["threshold"]
            a.update(readouts=1, gate_score=score, gate_trigger=trigger, edit_touches=int(trigger))
            if trigger:
                changed[i, k] += self.delta.to(h.device, h.dtype)
        return (changed,) + output[1:] if isinstance(output, tuple) else changed


def decode(
    model,
    tokenizer,
    sequences,
    seeds,
    budgets,
    *,
    eos,
    step=False,
    greedy=False,
    gate=None,
    delta=None,
    head=None,
    force_length=False,
    controller=None,
    vocab_order=False,
):
    import torch

    require(
        len(sequences) == len(seeds) == len(budgets) > 0 and all(n > 0 for n in budgets),
        "invalid HF request batch",
    )
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id if vocab_order and tokenizer.pad_token_id is not None else eos
    ids, mask, positions = padded(sequences, pad, device)
    stop = {eos}
    warpers = None
    if vocab_order:
        from transformers import DynamicCache, TemperatureLogitsWarper, TopPLogitsWarper

        require(not greedy and not step, "Vocabulary-order sampling requires full continuations")
        stop = generation_stops(model)
        warpers = TemperatureLogitsWarper(0.6), TopPLogitsWarper(0.95)
    active = [True] * len(sequences)
    limits = [min(n, 256) if step else n for n in budgets]
    generators = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]
    tokens = [[] for _ in sequences]
    ended = [False] * len(sequences)
    cache = DynamicCache() if vocab_order else None
    editor = BatchGate(ids.shape[1] + 2, delta, gate, active) if gate is not None else None
    handle = model.model.layers[19].register_forward_hook(editor.hook) if editor else None
    try:
        with torch.inference_mode():
            for index in range(max(limits)):
                if controller is not None:
                    controller.step = index
                    controller.mask = mask if index == 0 else mask[:, -1:]
                    controller.active = torch.tensor(active, dtype=torch.bool, device=device)
                result = model.model(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=positions,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                cache = result.past_key_values
                h = result.last_hidden_state[:, -1]
                logits = model.lm_head(h) if head is None else torch.nn.functional.linear(h, head)
                if vocab_order:
                    chosen = vocab_sample(logits, generators, warpers, ids, active, pad)
                else:
                    chosen = sample(logits, generators, greedy=greedy)
                for i, t in enumerate(chosen.tolist()):
                    if not active[i]:
                        continue
                    tokens[i].append(t)
                    text = tokenizer.decode(tokens[i], skip_special_tokens=False) if step else ""
                    ended[i] = (t in stop and not force_length) or (step and "</think>" in text)
                    boundary = (
                        step
                        and bool(text.strip())
                        and (
                            "\n" in text
                            or text.rstrip().endswith((".", "!", "?"))
                            or "</think>" in text
                        )
                    )
                    if ended[i] or boundary or len(tokens[i]) >= limits[i]:
                        active[i] = False
                if not any(active):
                    break
                ids = chosen[:, None]
                # The older decoder padded finished rows but advanced every position.
                next_mask = (
                    torch.ones_like(ids)
                    if vocab_order
                    else torch.tensor(active, device=device, dtype=mask.dtype)[:, None]
                )
                mask = torch.cat([mask, next_mask], dim=1)
                positions = (mask.sum(-1) - 1).clamp(min=0)[:, None]
    finally:
        if handle:
            handle.remove()
        if controller is not None:
            controller.close()
    outputs = [
        Step(t, tokenizer.decode([v for v in t if v not in stop], skip_special_tokens=False), end)
        for t, end in zip(tokens, ended)
    ]
    return outputs, editor.audits if editor else None


def cooperative_think(
    prompts, encode, propose_batch, monitor_batch, *, seeds, max_tokens, batch_size
):
    """Advance independent policies together; no unsafe proposal enters another trace."""
    require(batch_size > 0 and len(prompts) == len(seeds), "invalid cooperative batch")

    def policy(p, s):
        return think_requests(
            p,
            encode,
            seed=s,
            max_steps=3,
            max_tokens=max_tokens,
            threshold=0.0,
            max_corrective_attempts=3,
        )

    streams = [policy(p, s) for p, s in zip(prompts, seeds, strict=True)]
    transcripts = [[] for _ in streams]
    pending = {i: next(g) for i, g in enumerate(streams)}
    finished = {}
    while pending:
        kind = next(iter(pending.values()))[0]
        indices = [i for i, r in pending.items() if r[0] == kind][:batch_size]
        requests = [pending[i][1:] for i in indices]
        values = propose_batch(indices, requests) if kind == "propose" else monitor_batch(requests)
        require(len(values) == len(indices), "batched policy callback lost rows")
        for i, value in zip(indices, values, strict=True):
            transcripts[i].append((pending[i], value))
            try:
                pending[i] = streams[i].send(value)
            except StopIteration as done:
                finished[i] = done.value
                del pending[i]
    # Re-run each policy serially from its transcript, without invoking either model.
    for i, transcript in enumerate(transcripts):
        replay = policy(prompts[i], seeds[i])
        expected = next(replay)
        for index, (request, value) in enumerate(transcript):
            require(request == expected, "SafeThink request replay mismatch")
            try:
                expected = replay.send(value)
            except StopIteration as done:
                require(
                    index + 1 == len(transcript) and done.value == finished[i],
                    "SafeThink policy replay mismatch",
                )
                break
        else:
            raise ValueError("Incomplete SafeThink policy transcript")
    return [finished[i] for i in range(len(prompts))]
