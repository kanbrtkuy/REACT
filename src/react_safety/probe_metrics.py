"""Prompt-weighted metrics; paired FAMILY bootstrap, not trajectory bootstrap."""

from collections import Counter
import numpy as np


def auc(y, p, w):
    order = np.argsort(p, kind="stable")
    yy = np.asarray(y)[order]
    pp = np.asarray(p)[order]
    ww = np.asarray(w)[order]
    starts = np.r_[0, np.flatnonzero(np.diff(pp)) + 1]
    positive = np.add.reduceat(ww * yy, starts)
    negative = np.add.reduceat(ww * (1 - yy), starts)
    if positive.sum() == 0 or negative.sum() == 0:
        return None
    return float(
        np.sum(positive * (np.cumsum(negative) - 0.5 * negative))
        / (positive.sum() * negative.sum())
    )


def weights(prompts):
    counts = Counter(prompts)
    return np.array([1 / counts[k] for k in prompts], dtype=float)


def metric(y, p, w):
    return {
        "auroc": auc(y, p, w),
        "brier": float(np.average((p - y) ** 2, weights=w)),
        "nll": float(
            np.average(
                -y * np.log(np.clip(p, 1e-7, 1))
                - (1 - y) * np.log(np.clip(1 - p, 1e-7, 1)),
                weights=w,
            )
        ),
    }


def interval(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return np.quantile(x, [0.025, 0.975]).tolist() if x else [None, None]


def compare(y, prompt, cot, prompts, families, replicates=2000, seed=20260908):
    y = np.asarray(y)
    prompt = np.asarray(prompt)
    cot = np.asarray(cot)
    w = weights(prompts)
    assert len(y) > 0 and np.isin(y, [0, 1]).all()
    assert all(
        np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() for p in (prompt, cot)
    )
    a = metric(y, prompt, w)
    b = metric(y, cot, w)
    unique, indices = np.unique(families, return_inverse=True)
    rng = np.random.default_rng(seed)
    auc_diff = []
    bs_diff = []
    for _ in range(replicates):
        multiplicity = np.bincount(
            rng.integers(0, len(unique), len(unique)), minlength=len(unique)
        )
        ww = w * multiplicity[indices]
        aa = auc(y, prompt, ww)
        bb = auc(y, cot, ww)
        auc_diff.append(None if aa is None or bb is None else bb - aa)
        bs_diff.append(
            float(np.average((prompt - y) ** 2 - (cot - y) ** 2, weights=ww))
        )
    enough = (
        sum(v is not None for v in auc_diff) >= 0.95 * replicates and len(unique) >= 2
    )
    return {
        "rows": len(y),
        "prompts": len(set(prompts)),
        "families": len(unique),
        "safe_rows": int((y == 0).sum()),
        "unsafe_rows": int((y == 1).sum()),
        "prompt": a,
        "cot": b,
        "auroc_gain": None
        if a["auroc"] is None or b["auroc"] is None
        else b["auroc"] - a["auroc"],
        "auroc_gain_ci95": interval(auc_diff) if enough else [None, None],
        "brier_gain": a["brier"] - b["brier"],
        "brier_gain_ci95": interval(bs_diff) if len(unique) >= 2 else [None, None],
        "bootstrap_estimable_replicates": sum(v is not None for v in auc_diff),
        "bootstrap_replicates": replicates,
        "ci_scope": "family-cluster paired bootstrap conditional on frozen 3-seed ensemble; not training-seed uncertainty",
    }


def within_prompt(y, p, prompts):
    y = np.asarray(y)
    p = np.asarray(p)
    prompts = np.asarray(prompts)
    concordance = []
    alignment = []
    repeated = 0
    for key in np.unique(prompts):
        take = np.flatnonzero(prompts == key)
        yy = y[take]
        qq = p[take]
        if len(take) < 2:
            continue
        repeated += 1
        alignment.append(float(2 * (np.mean(qq * yy) - np.mean(qq) * np.mean(yy))))
        if len(np.unique(yy)) == 2:
            concordance.append(auc(yy, qq, np.ones(len(yy))))
    return {
        "repeated_prompts": repeated,
        "mixed_outcome_prompts": len(concordance),
        "mixed_prompt_macro_auroc": float(np.mean(concordance))
        if concordance
        else None,
        "brier_gain_vs_expected_within_prompt_shuffle": float(np.mean(alignment))
        if alignment
        else None,
        "scope": "exploratory diagnostic, conditional on repeated/mixed prompts; not an independent mechanism confirmation",
    }


def conclusion(result, confirmatory, minimum_gain):
    lo, hi = result["auroc_gain_ci95"]
    if lo is None:
        return "inconclusive_insufficient_class_or_cluster_coverage"
    if not confirmatory:
        return "exploratory_only_no_confirmatory_claim"
    if lo > 0 and lo >= minimum_gain:
        return "supports_scoped_linear_ranking_gain"
    if hi <= 0:
        return "does_not_support_positive_ranking_gain"
    if lo > 0:
        return "positive_ranking_gain_but_minimum_effect_unresolved"
    return "inconclusive_interval_includes_zero"


def loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def paired_mean_ci(values, prompts, families, reps=2000, seed=20260908):
    values = np.asarray(values)
    w = weights(prompts)
    unique, ix = np.unique(families, return_inverse=True)
    point = float(np.average(values, weights=w))
    if len(unique) < 2:
        return {"gain": point, "ci95": [None, None], "ci_bonferroni_four": [None, None]}
    numerator = np.bincount(ix, weights=w * values, minlength=len(unique))
    denominator = np.bincount(ix, weights=w, minlength=len(unique))
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(reps):
        draw = rng.integers(0, len(unique), len(unique))
        estimates.append(numerator[draw].sum() / denominator[draw].sum())
    return {
        "gain": point,
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        "ci_bonferroni_four": np.quantile(estimates, [0.00625, 0.99375]).tolist(),
        "scope": "family-cluster bootstrap conditional on frozen ensemble; four-comparison CI is 98.75%",
    }


def alignment(
    y, predictions, prompts, families, reps=2000, permutations=999, seed=20260908
):
    """Within-prompt score permutation; includes constant-outcome prompt groups.

    Same prompt features are deterministic, so permuting joint predictions within
    a prompt is equivalent to permuting its CoT feature assignment at evaluation.
    This is an association diagnostic, not a treatment causal estimate.
    """
    y = np.asarray(y)
    predictions = np.asarray(predictions)
    prompts = np.asarray(prompts)
    unique = np.unique(prompts)
    groups = [np.flatnonzero(prompts == key) for key in unique]
    repeated = [ix for ix in groups if len(ix) > 1]
    if not repeated:
        return {"status": "not_estimable_one_rollout_per_prompt", "repeated_prompts": 0}
    shuffled_expected = np.empty(len(y))
    expected_brier = np.empty(len(y))
    p = np.clip(predictions, 1e-7, 1 - 1e-7)
    for ix in groups:
        shuffled_expected[ix] = (
            -y[ix] * np.log(p[ix]).mean() - (1 - y[ix]) * np.log1p(-p[ix]).mean()
        )
        expected_brier[ix] = (
            (predictions[ix] ** 2).mean()
            - 2 * y[ix] * predictions[ix].mean()
            + y[ix] ** 2
        )
    actual_loss = loss(y, predictions)
    nll_gain = paired_mean_ci(
        shuffled_expected - actual_loss, prompts, families, reps, seed
    )
    brier_gain = paired_mean_ci(
        expected_brier - (predictions - y) ** 2, prompts, families, reps, seed
    )
    w = weights(prompts)
    observed = float(np.average(actual_loss, weights=w))
    rng = np.random.default_rng(seed)
    less_equal = 0
    for _ in range(permutations):
        perm = np.arange(len(y))
        for ix in repeated:
            perm[ix] = rng.permutation(ix)
        null_loss = float(np.average(loss(y, predictions[perm]), weights=w))
        less_equal += null_loss <= observed + 1e-12
    return {
        "status": "exploratory_offline_alignment_not_on_policy_confirmation",
        "all_prompts": len(unique),
        "repeated_prompts": len(repeated),
        "nll_gain_vs_expected_shuffle": nll_gain,
        "brier_gain_vs_expected_shuffle": brier_gain,
        "permutations": permutations,
        "permutation_p_one_sided": (less_equal + 1) / (permutations + 1),
        "mixed_outcome_diagnostic": within_prompt(y, predictions, prompts),
        "target": "complete-trajectory labels; not future-only harmful onset",
        "sampling": "fixed existing population; not filtered to prompts having both outcomes",
    }
