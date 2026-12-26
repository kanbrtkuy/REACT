"""Fail-closed data/receipt IO. Never log prompt or response bodies."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    with Path(path).open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    require(all(isinstance(r, dict) for r in rows), "Expected JSON objects")
    return rows


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    with os.fdopen(fd, "w") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_rows(path, rows):
    with Path(path).open("x") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def new_output(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def finish(out, kind, **details):
    out = Path(out)
    files = {
        p.name: file_hash(p) for p in out.iterdir() if p.is_file() and p.name != "COMPLETE.json"
    }
    write_json(
        out / "COMPLETE.json",
        {"complete": True, "kind": kind, "files": files, **details},
    )


def verify(out):
    out = Path(out)
    receipt = read_json(out / "COMPLETE.json")
    require(receipt["complete"], "Incomplete artifact")
    for name, expected in receipt["files"].items():
        require(Path(name).name == name, "Receipt path traversal")
        require(file_hash(out / name) == expected, "Artifact hash mismatch: " + name)
    return receipt


def emit(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)
