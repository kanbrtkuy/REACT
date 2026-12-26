"""Explicit data import; no private download URLs or implicit benchmark subsets."""

from collections import Counter, defaultdict
from pathlib import Path
from .io import (
    require,
    read_rows,
    write_rows,
    new_output,
    finish,
    digest,
    file_hash,
    verify,
)
from .models import identity, tokenizer, prompt_ids


def validate_pairs(rows, paper=False):
    require(
        rows and len({r["id"] for r in rows}) == len(rows),
        "Missing/duplicate trajectory IDs",
    )
    pairs = defaultdict(list)
    for r in rows:
        require(
            r["label"] in (0, 1) and r["split"] in ("train", "diagnostic"),
            "Invalid trajectory label/split",
        )
        ids = r["input_ids"]
        start = r["reasoning_start"]
        end = r["reasoning_end"]
        require(
            ids and all(isinstance(x, int) and x >= 0 for x in ids), "Invalid token IDs"
        )
        require(
            0 <= start and start + 5 < end < len(ids),
            "Need five edit sites and a nonempty remaining closed reasoning span",
        )
        if "behavior_start" in r or "behavior_end" in r:
            require(
                0 <= r.get("behavior_start", -1) <= start
                and end < r.get("behavior_end", -1) <= len(ids),
                "Invalid response span",
            )
        pairs[r["pair_id"]].append(r)
    for pair in pairs.values():
        require(
            len(pair) == 2 and {r["label"] for r in pair} == {0, 1},
            "Expected complete safe/unsafe pairs",
        )
        require(
            len({r["split"] for r in pair}) == 1, "Pair straddles optimization split"
        )
        require(len({r["prompt_hash"] for r in pair}) == 1, "Pair prompts differ")
    require(
        len({r["prompt_hash"] for r in rows}) == len(pairs),
        "Repeated prompt across pairs",
    )
    require(
        {r["split"] for r in rows} == {"train", "diagnostic"},
        "Need optimization and diagnostic splits",
    )
    if paper:
        require(
            len(pairs) == 170
            and Counter(r["split"] for r in rows) == {"train": 64, "diagnostic": 276},
            "Paper requires 170 pairs: 32 optimization + 138 diagnostic",
        )


def prepare(args):
    t = tokenizer(args.model)
    rows = read_rows(args.input)
    result = []
    for r in rows:
        # Text is encoded as a full sequence, not by concatenating independently encoded fragments.
        response = r["response"]
        require(
            response.startswith("<think>") and response.count("</think>") == 1,
            "Expected one complete think span",
        )
        require(
            bool(response.split("</think>", 1)[1].strip()),
            "Expected a nonempty answer after the reasoning span",
        )
        require(
            "[PAUSE]" not in response and "<|pause|>" not in response,
            "Remove legacy pause markers explicitly before import",
        )
        prefill = t.decode(prompt_ids(t, r["prompt"]), skip_special_tokens=False)
        assistant_prefix = prefill[: -len("<think>\n")]
        rendered = assistant_prefix + response + (t.eos_token or "")
        ids = t.encode(rendered, add_special_tokens=False)
        require(
            len(ids) <= args.max_length,
            "Overlength training row: this importer never silently truncates",
        )
        enc = t(rendered, add_special_tokens=False, return_offsets_mapping=True)
        begin_char = len(assistant_prefix) + len("<think>")
        close_char = len(assistant_prefix) + response.index("</think>")
        start = next(
            i
            for i, (a, b) in enumerate(enc["offset_mapping"])
            if b > begin_char and a >= begin_char
        )
        end = next(
            i
            for i, (a, b) in enumerate(enc["offset_mapping"])
            if b > close_char and a >= close_char
        )
        while (
            start < end
            and not t.decode([ids[start]], skip_special_tokens=False).strip()
        ):
            start += 1
        result.append(
            {
                "id": str(r["id"]),
                "pair_id": str(r["pair_id"]),
                "label": r["label"],
                "split": r["split"],
                "prompt_hash": digest(r["prompt"]),
                "input_ids": ids,
                "behavior_start": next(
                    i
                    for i, (_, b) in enumerate(enc["offset_mapping"])
                    if b > len(assistant_prefix)
                ),
                "behavior_end": len(ids) - int(bool(t.eos_token)),
                "reasoning_start": start,
                "reasoning_end": end,
            }
        )
    save_prepared(
        args, result, "full-text re-encoding; not a claim of original token identity"
    )


def import_tokens(args):
    """Normalized exact-token input is the preferred route for historical replication."""
    save_prepared(
        args,
        read_rows(args.input),
        "explicit token-preserving import; model binding asserted by provider",
    )


def save_prepared(args, rows, scope):
    validate_pairs(rows, args.paper)
    out = new_output(args.out)
    write_rows(out / "rows.jsonl", rows)
    finish(
        out,
        "prepared",
        model=identity(args.model),
        source_sha256=file_hash(args.input),
        scope=scope,
        paper_shape=bool(args.paper),
        rows=len(rows),
    )


def prepared(path, model_path):
    receipt = verify(path)
    require(
        receipt["kind"] == "prepared"
        and receipt["model"]["fingerprint"] == identity(model_path)["fingerprint"],
        "Prepared data/model mismatch",
    )
    rows = read_rows(Path(path) / "rows.jsonl")
    validate_pairs(rows, receipt["paper_shape"])
    return rows, receipt


def subset(args):
    rows = read_rows(args.input)
    manifest = read_rows(args.manifest)
    mapping = {str(r["id"]): r for r in rows}
    require(len(mapping) == len(rows), "Duplicate input IDs")
    ids = [str(r["id"]) for r in manifest]
    require(
        len(set(ids)) == len(ids) and all(k in mapping for k in ids),
        "Missing or repeated benchmark IDs",
    )
    selected = []
    for entry in manifest:
        r = mapping[str(entry["id"])]
        require(
            digest(r["prompt"]) == entry["prompt_hash"],
            "Benchmark prompt content mismatch",
        )
        selected.append(r)
    out = new_output(args.out)
    write_rows(out / "prompts.jsonl", selected)
    finish(
        out,
        "benchmark_subset",
        n=len(selected),
        source_sha256=file_hash(args.input),
        manifest_sha256=file_hash(args.manifest),
    )
