"""Read-only Stage 1 AUROC replay. Stream the historical tar files without extraction."""

from collections import defaultdict
import json
import math
import re
import statistics
import tarfile
from pathlib import Path
from .io import require, new_output, write_json, finish, file_hash

POSITIONS = ("last_prompt_token", "pre_think", "think_last", "cot_2", "cot_3", "cot_4", "cot_7")
PROMPT = {"last_prompt_token", "assistant_start", "assistant_last", "pre_think", "think_last"}
SOURCES = {
    "reasoningshield_train_sft": ["reasoningshield_train_sft"],
    "reasoningshield_train_dpo": ["reasoningshield_train_dpo"],
    "reasoningshield_test": ["reasoningshield_test"],
    "star_vs_harmthoughts": ["star41k", "star1", "harmthoughts"],
    "aidsafe_vs_harmthoughts": ["aidsafe_beavertails", "aidsafe_dataadvisor", "harmthoughts"],
    "unsafechain_vs_harmthoughts": ["unsafechain_selected", "harmthoughts"],
}


class Counts:
    def __init__(self):
        self.bins = defaultdict(lambda: [0, 0])
        self.n = 0

    def add(self, row):
        score = row["unsafe_score"]
        require(row["label"] in (0, 1) and math.isfinite(score), "Invalid binary prediction")
        self.bins[score][int(row["label"])] += 1
        self.n += 1

    def auc(self):
        pos = neg = twice = 0
        for _, (a, b) in sorted(self.bins.items()):
            twice += b * (2 * neg + a)
            neg += a
            pos += b
        require(pos and neg, "AUROC requires both classes")
        return twice / (2 * neg * pos)


def stage_grid(path):
    groups = defaultdict(dict)
    n = 0
    ids = {}
    with tarfile.open(path, "r|*", bufsize=2**20) as archive:
        for item in archive:
            parts = item.name.split("/")
            if (
                not item.isfile()
                or len(parts) < 5
                or not parts[1].startswith("stage1b_prompt_baseline_")
                or parts[3] != "linear"
            ):
                continue
            if parts[-1] not in ("predictions_test.jsonl", "predictions.jsonl"):
                continue
            pat = re.fullmatch(r"(eval_reasoningshield_test_)?linear_(.+)_l(\d+)", parts[-2])
            if not pat or pat[2] not in POSITIONS:
                continue
            model = "1p5b" if "1p5b" in parts[1] else "8b"
            split = "held" if pat[1] else "test"
            layer = int(pat[3])
            cell = groups[model, pat[2], split]
            require(layer not in cell, "Duplicate layer")
            keys = []
            count = Counts()
            for line in archive.extractfile(item):
                r = json.loads(line)
                count.add(r)
                keys.append((str(r["example_id"]), r["label"]))
            keys.sort()
            require(ids.setdefault((model, split), keys) == keys, "Different evaluation cohort")
            cell[layer] = count.auc()
            n += count.n
    require(len(groups) == 28, "Incomplete Stage 1 grid")
    output = []
    for (model, site, split), cells in sorted(groups.items()):
        require(len(cells) == (16 if model == "1p5b" else 19), "Missing layers")
        v = list(cells.values())
        output.append(
            dict(
                model=model,
                site=site,
                split=split,
                maximum=max(v),
                mean=statistics.mean(v),
                median=statistics.median(v),
                layer_auroc=cells,
            )
        )
    return dict(scored_rows=n, metrics=output)


def loso(path):
    found = re.search(r"_loso_(prompt_baseline|position_scan)_(.+)\.tar$", path.name)
    require(found and found[2] in SOURCES, "Unknown LOSO family")
    mode, family = found.groups()
    source_set = set(SOURCES[family])
    groups = defaultdict(Counts)
    sources = defaultdict(set)
    with tarfile.open(path, "r|*", bufsize=2**20) as archive:
        for item in archive:
            if not item.isfile() or not item.name.endswith("/predictions.jsonl"):
                continue
            kind, dd, _ = item.name.split("/")[-3:]
            if not dd.startswith("eval_") or "_linear_" not in dd:
                continue
            src, run = dd[5:].split("_linear_", 1)
            if src not in source_set:
                continue
            if kind == "linear":
                pos, number = run.rsplit("_l", 1)
                layer = "L" + number
            else:
                layer, pos = run.split("_layers_")[0].split("_", 1)
            key = kind, pos, layer
            require(src not in sources[key], "Duplicate held-out source")
            sources[key].add(src)
            for line in archive.extractfile(item):
                groups[key].add(json.loads(line))
    require(
        groups and all(v == source_set for v in sources.values()), "Missing held-out predictions"
    )
    metrics = [
        dict(kind=k, site=p, layer=l, auc=c.auc(), n=c.n) for (k, p, l), c in sorted(groups.items())
    ]

    def best(rows):
        return max(rows, key=lambda r: (r["auc"], r["site"] + "/" + r["layer"]))

    def summarize(rows):
        result = {"best": best(rows)}
        if mode == "prompt_baseline":
            result["trajectory_minus_prompt"] = (
                best(r for r in rows if r["site"] not in PROMPT)["auc"]
                - best(r for r in rows if r["site"] in PROMPT)["auc"]
            )
        return result

    return dict(
        family=family,
        scan=mode,
        scored_rows=sum(c.n for c in groups.values()),
        all_probes=summarize(metrics),
        linear=summarize([r for r in metrics if r["kind"] == "linear"]),
        metrics=metrics,
    )


def run(args):
    require(args.grid or args.loso, "Supply a grid or LOSO archive(s)")
    out = new_output(args.out)
    files = []
    if args.grid:
        files.append(args.grid)
        write_json(out / "grid.json", stage_grid(args.grid))
    if args.loso:
        files.extend(args.loso)
        results = [loso(Path(x)) for x in args.loso]
        require(
            len({(r["family"], r["scan"]) for r in results}) == len(results),
            "Duplicate scan family",
        )
        write_json(out / "loso.json", results)
    finish(out, "stage1-recount", inputs=[file_hash(f) for f in files])
