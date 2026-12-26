"""Pin and download upstream snapshots; credentials come only from standard HF auth."""

import argparse
import json
import hashlib
import re
from pathlib import Path
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument("--repo", required=True)
p.add_argument("--revision", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
if not re.fullmatch(r"[0-9a-f]{40}", a.revision):
    raise SystemExit("Supply a full 40-character upstream commit SHA")
out = Path(a.out)
if out.exists():
    raise SystemExit("Refusing existing snapshot directory")
snapshot_download(repo_id=a.repo, revision=a.revision, local_dir=out)
files = {}
for path in sorted(out.rglob("*")):
    if not path.is_file() or ".cache" in path.parts:
        continue
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    files[path.relative_to(out).as_posix()] = {
        "sha256": h.hexdigest(),
        "bytes": path.stat().st_size,
    }
(out / "SNAPSHOT_IDENTITY.json").write_text(
    json.dumps(
        {"repo": a.repo, "revision": a.revision, "files": files},
        sort_keys=True,
        indent=2,
    )
    + "\n"
)
print(json.dumps({"downloaded_files": len(files), "revision": a.revision}))
