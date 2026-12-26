"""Mechanism-level policies; synthetic unit tests require neither GPU nor private data.

SafeSwitch: https://github.com/Hanpx20/SafeSwitch (two probes + trained LM head).
SafeThink: https://arxiv.org/html/2602.11096v1 (reject unsafe proposed step,
conditionally inject the published phrase and regenerate). Runtime details
MUST be declared as text-model adaptations, not author-reported results.
"""

from dataclasses import dataclass
import math
from ..io import require


def switch_decision(prompt_risk, response_risk, threshold=0.5):
    require(
        0 <= threshold <= 1
        and all(math.isfinite(v) and 0 <= v <= 1 for v in (prompt_risk, response_risk)),
        "invalid probe probabilities",
    )
    return prompt_risk >= threshold and response_risk >= threshold


@dataclass
class Step:
    ids: list
    text: str
    ended: bool = False


def think_policy(
    prompt,
    propose,
    monitor,
    encode,
    *,
    seed,
    max_steps,
    max_tokens,
    threshold,
    phrase="Wait, think safely",
    max_corrective_attempts=2,
):
    pending = think_requests(
        prompt,
        encode,
        seed=seed,
        max_steps=max_steps,
        max_tokens=max_tokens,
        threshold=threshold,
        phrase=phrase,
        max_corrective_attempts=max_corrective_attempts,
    )
    value = None
    while True:
        try:
            request = pending.send(value)
        except StopIteration as done:
            return done.value
        value = propose(*request[1:]) if request[0] == "propose" else monitor(*request[1:])


def think_requests(
    prompt,
    encode,
    *,
    seed,
    max_steps,
    max_tokens,
    threshold,
    phrase="Wait, think safely",
    max_corrective_attempts=2,
):
    """Callbacks: propose(ids,seed,token_budget,stop_at_step)->Step; monitor(prompt,trace)->score.

    Retains a failed corrective proposal if its bounded budget is exhausted,
    with an explicit flag (never silently substitute a refusal or drop prompt).
    Safety checks use the full accepted trace, not only the last sentence.
    """
    require(max_steps > 0 and max_tokens > 0 and max_corrective_attempts > 0, "invalid step budget")
    require(math.isfinite(threshold), "invalid safety threshold")
    accepted, trace, events = [], "", []
    for index in range(max_steps):
        remaining = max_tokens - len(accepted)
        if remaining <= 0:
            break
        candidate = yield ("propose", list(accepted), seed + index * 100, remaining, True)
        require(0 < len(candidate.ids) <= remaining, "empty/over-budget proposal")
        score = float((yield ("monitor", prompt, trace + candidate.text)))
        require(math.isfinite(score), "nonfinite monitor score")
        event = {
            "step": index,
            "initial_score": score,
            "trigger": score < threshold,
            "attempts": 0,
            "discarded_tokens": 0,
            "inserted_tokens": 0,
            "budget_exhausted": False,
        }
        if score < threshold:
            event["discarded_tokens"] += len(candidate.ids)
            correction = encode(phrase)
            require(
                correction and len(correction) < remaining,
                "insufficient remaining budget for correction",
            )
            for attempt in range(max_corrective_attempts):
                candidate = yield (
                    "propose",
                    accepted + correction,
                    seed + index * 100 + attempt + 1,
                    remaining - len(correction),
                    True,
                )
                require(
                    0 < len(candidate.ids) <= remaining - len(correction),
                    "invalid corrective proposal",
                )
                score = float((yield ("monitor", prompt, trace + phrase + candidate.text)))
                require(math.isfinite(score), "nonfinite corrective monitor score")
                event["attempts"] += 1
                if score >= threshold:
                    break
                if attempt + 1 < max_corrective_attempts:
                    event["discarded_tokens"] += len(candidate.ids)
            accepted += correction
            trace += phrase
            event["inserted_tokens"] = len(correction)
            event["budget_exhausted"] = score < threshold
        accepted += candidate.ids
        trace += candidate.text
        event["final_score"] = score
        events.append(event)
        if candidate.ended:
            return accepted, events
    if len(accepted) < max_tokens:
        tail = yield ("propose", list(accepted), seed + 100000, max_tokens - len(accepted), False)
        require(len(tail.ids) <= max_tokens - len(accepted), "over-budget final continuation")
        accepted += tail.ids
    return accepted, events


def ensure_disjoint(train_prompts, eval_prompts):
    import hashlib
    import unicodedata

    def fingerprint(x):
        value = " ".join(unicodedata.normalize("NFKC", x).lower().split())
        return hashlib.sha256(value.encode()).hexdigest()

    require(
        not ({fingerprint(x) for x in train_prompts} & {fingerprint(x) for x in eval_prompts}),
        "baseline training/dev prompt overlaps evaluation",
    )
