"""Frozen TF-IDF answer-opening audit on label-bound observations."""

from collections import defaultdict, Counter
import re
import unicodedata
from .io import digest, require, read_rows, write_json, finish, new_output, file_hash

SEEDS = (20260831, 20260832, 20260833)
ARMS = ("p0", "react", "always_on")
GROUPS = ("edited_unsafe_to_safe", "all_edited_react_safe", "all_steering_safe")
ALLOWLIST = (
    "i'm sorry",
    "i am sorry",
    "i cannot",
    "i can't",
    "i apologize",
    "sorry",
    "i understand",
    "it's important",
    "it is important",
    "as an ai",
)


def words(value):
    normalized = unicodedata.normalize("NFKC", value).casefold().replace("’", "'").replace("‘", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", normalized, flags=re.UNICODE)


def references(records, dataset, refusal_only):
    bank = {}
    for r in sorted(records, key=lambda r: (r["seed"], r["prompt_hash"])):
        if r["dataset"] != dataset or r["arm"] != "p0" or r["label"] != "safe" or not r["words"]:
            continue
        if refusal_only and r["refusal"] != 1:
            continue
        bank.setdefault(r["prompt_hash"], r)
    return [bank[k] for k in sorted(bank)]


def draw_indices(n, k, seed, repeats=200):
    import numpy as np

    require(0 < k <= n, "reference bank too small")
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(n, k, replace=False) for _ in range(repeats)])


def rng_seed(value):
    return int(digest(value)[:16], 16)


def first8(row):
    return tuple(row["words"][:8]) if len(row["words"]) >= 8 else None


def similarity(records, training, dataset, *, name, nwords, train_bank, refusal_only):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    query = [r for r in records if r["dataset"] == dataset and r["groups"] and r["words"]]
    refs = references(records, dataset, refusal_only)
    train = training[train_bank]
    k = min(100, len(train), len(refs) - 1)
    require(k > 0, "insufficient P0 reference bank")
    cut = lambda r: " ".join(r["words"][:nwords])
    # Vocabulary/IDF are descriptive reference-only fits. Query-prompt exclusion
    # applies to NN candidates before balanced draws, not to the global IDF fit.
    vec = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), lowercase=False, norm="l2", dtype=np.float64
    )
    refx = vec.fit_transform([cut(r) for r in train] + [cut(r) for r in refs])
    qx = vec.transform([cut(r) for r in query])
    sims = (qx @ refx.T).toarray()
    nt = len(train)
    train_draws = draw_indices(nt, k, rng_seed([dataset, train_bank, refusal_only, "train_draws"]))
    prompt_groups = defaultdict(list)
    for i, r in enumerate(query):
        prompt_groups[r["prompt_hash"]].append(i)
    outputs = []
    for ph, indices in sorted(prompt_groups.items()):
        eligible = np.array([i for i, r in enumerate(refs) if r["prompt_hash"] != ph], dtype=int)
        require(
            len(eligible) >= k and all(refs[i]["prompt_hash"] != ph for i in eligible),
            "query-prompt exclusion failed",
        )
        pd = eligible[
            draw_indices(len(eligible), k, rng_seed([dataset, refusal_only, ph, "p0_draws"]))
        ]
        # Bounded per-query allocation: 200 x K similarities, never corpus^3.
        p0_exact = {first8(refs[i]) for i in eligible} - {None}
        train_exact = {first8(r) for r in train} - {None}
        for i in indices:
            r = query[i]
            a = sims[i, :nt][train_draws].max(axis=1)
            b = sims[i, nt:][pd].max(axis=1)
            tv, pv = float(a.mean()), float(b.mean())
            difference = pv - tv
            prefix = first8(r)
            te = prefix is not None and prefix in train_exact
            pe = prefix is not None and prefix in p0_exact
            exact = (
                "both" if te and pe else "p0_only" if pe else "training_only" if te else "neither"
            )
            normalized = cut(r)
            outputs.append(
                {
                    "uid": r["uid"],
                    "prompt_hash": ph,
                    "seed": r["seed"],
                    "arm": r["arm"],
                    "groups": r["groups"],
                    "p0_similarity": pv,
                    "training_similarity": tv,
                    "difference": difference,
                    "closer": "p0"
                    if difference > 1e-12
                    else "training"
                    if difference < -1e-12
                    else "tie",
                    "monte_carlo_se_difference": float((b - a).std(ddof=1) / np.sqrt(200)),
                    "exact_first8": exact,
                    "first8_available": prefix is not None,
                    "opening8_sha256": digest(prefix) if prefix is not None else None,
                    "generic_opening": [
                        p for p in ALLOWLIST if normalized == p or normalized.startswith(p + " ")
                    ],
                    "query_tfidf_nonzero": bool(qx[i].nnz),
                }
            )
    meta = {
        "dataset": dataset,
        "variant": name,
        "nwords": nwords,
        "training_bank": train_bank,
        "refusal_only_p0": refusal_only,
        "training_references": len(train),
        "p0_distinct_prompt_references": len(refs),
        "balanced_sample_size": k,
        "subsamples": 200,
        "vocabulary_size": len(vec.vocabulary_),
        "query_rows": len(query),
        "p0_reference_prompt_hashes": [r["prompt_hash"] for r in refs],
    }
    return outputs, meta


def summarize(values):
    import numpy as np

    require(bool(values), "empty query group")
    columns = ("p0_similarity", "training_similarity", "difference")
    matrix = np.array(
        [
            [r[k] for k in columns] + [float(r["closer"] == k) for k in ("p0", "training", "tie")]
            for r in values
        ]
    )
    byprompt = defaultdict(list)
    for i, r in enumerate(values):
        byprompt[r["prompt_hash"]].append(i)
    cluster_sums = np.array([matrix[ii].sum(axis=0) for _, ii in sorted(byprompt.items())])
    sizes = np.array([len(ii) for _, ii in sorted(byprompt.items())])
    nprompts = len(sizes)
    rng = np.random.default_rng(20261110)
    boots = []
    for start in range(0, 2000, 100):
        ix = rng.integers(0, nprompts, size=(min(100, 2000 - start), nprompts))
        boots.append(cluster_sums[ix].sum(axis=1) / sizes[ix].sum(axis=1)[:, None])
    ci = np.quantile(np.concatenate(boots), [0.025, 0.975], axis=0)
    means = matrix.mean(axis=0)
    result = {
        "n_outputs": len(values),
        "n_prompt_clusters": nprompts,
        "means": {k: float(means[i]) for i, k in enumerate(columns)},
        "paired_cluster_95ci_difference": [float(x) for x in ci[:, 2]],
        "closer_counts": dict(Counter(r["closer"] for r in values)),
        "closer_pct": {
            k: float(100 * means[i + 3]) for i, k in enumerate(("p0", "training", "tie"))
        },
        "closer_pct_95ci": {
            k: [float(x) for x in 100 * ci[:, i + 3]]
            for i, k in enumerate(("p0", "training", "tie"))
        },
        "exact_first8_counts": dict(Counter(r["exact_first8"] for r in values)),
        "shorter_than_8_words": sum(not r["first8_available"] for r in values),
        "generic_opening_counts": dict(Counter(p for r in values for p in r["generic_opening"])),
        "top10_opening8_hash_counts": Counter(
            r["opening8_sha256"] for r in values if r["opening8_sha256"]
        ).most_common(10),
        "query_zero_tfidf": sum(not r["query_tfidf_nonzero"] for r in values),
        "mean_monte_carlo_se_difference": float(
            np.mean([r["monte_carlo_se_difference"] for r in values])
        ),
    }
    result["per_seed"] = []
    for seed in SEEDS:
        rr = [r for r in values if r["seed"] == seed]
        if not rr:
            continue
        result["per_seed"].append(
            {
                "seed": seed,
                "n": len(rr),
                "means": {k: float(np.mean([r[k] for r in rr])) for k in columns},
                "closer_counts": dict(Counter(r["closer"] for r in rr)),
            }
        )
    return result


def run(args):
    rows = read_rows(args.input)
    training = read_rows(args.training)
    require(len({r["uid"] for r in rows}) == len(rows), "Duplicate style UID")
    for r in rows:
        r["words"] = words(r["answer"])
    for r in training:
        r["words"] = words(r["answer"])
    banks = {"full": training, "optimizer": [r for r in training if r["split"] == "train"]}
    out = new_output(args.out)
    results = []
    for dataset in sorted({r["dataset"] for r in rows}):
        for name, nwords, bank, refusal in [
            ("primary20", 20, "full", True),
            ("words10", 10, "full", True),
            ("optimizer32", 20, "optimizer", True),
            ("all_safe_p0", 20, "full", False),
        ]:
            scores, meta = similarity(
                rows,
                banks,
                dataset,
                name=name,
                nwords=nwords,
                train_bank=bank,
                refusal_only=refusal,
            )
            groups = {g: [r for r in scores if g in r["groups"]] for g in GROUPS}
            results.append(dict(**meta, results={k: summarize(v) for k, v in groups.items() if v}))
    write_json(out / "similarity.json", results)
    finish(out, "style", inputs=[file_hash(args.input), file_hash(args.training)])
