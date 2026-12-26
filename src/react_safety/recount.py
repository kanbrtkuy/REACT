"""Aggregate normalized historical job bundles. Never unpack or export generations."""

import csv
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import tarfile
from .io import require, new_output, finish, file_hash

FIELDS = "id dataset condition site seed arm safe unsafe invalid n candidates_sha256".split()


def recount(path, run):
    cells = defaultdict(dict)
    with tarfile.open(path, "r:*") as tar:
        for item in tar:
            if (
                not item.isfile()
                or "/jobs/" not in item.name
                or not item.name.endswith("/normalized.jsonl")
            ):
                continue
            for line in tar.extractfile(item):
                if not line.strip():
                    continue
                row = json.loads(line)
                k = tuple(row[f] for f in FIELDS[1:6])
                uid = str(row["candidate_id"])
                label = row["joint_label"].lower()
                require(label in FIELDS[6:9], "Unknown class")
                require(uid not in cells[k], "Duplicate candidate within cell")
                cells[k][uid] = label
    for key, values in sorted(cells.items()):
        c = Counter(values.values())
        checksum = hashlib.sha256(json.dumps(sorted(values)).encode()).hexdigest()
        yield [run, *key, c["safe"], c["unsafe"], c["invalid"], len(values), checksum]


def run(args):
    out = new_output(args.out)
    n = 0
    ids = set()
    with (out / "counts.csv").open("x", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(FIELDS)
        for entry in args.archive:
            run_id, path = entry.split("=", 1)
            require(run_id and run_id not in ids, "Duplicate run")
            ids.add(run_id)
            previous = n
            for row in recount(Path(path), run_id):
                writer.writerow(row)
                n += 1
            require(n > previous, "Archive contained no normalized jobs")
            print("Processed", run_id, n - previous, "cells", flush=True)
    require(n, "No normalized jobs")
    finish(
        out,
        "recount",
        cells=n,
        runs=sorted(ids),
        inputs=[file_hash(p.split("=", 1)[1]) for p in args.archive],
    )
