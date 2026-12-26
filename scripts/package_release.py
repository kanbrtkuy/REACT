"""Build a deterministic source ZIP; explicit roots only, no project data."""

import argparse
import hashlib
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOP = {
    ".gitignore",
    "CITATION.cff",
    "assets/overview.png",
    "README.md",
    "pyproject.toml",
    "requirements-core.txt",
    "requirements-cuda.txt",
    "requirements-judge.txt",
    "NOTICE.md",
}
ALLOWED = {
    "src": {".py", ".txt", ".json"},
    "configs": {".json"},
    "docs": {".md", ".json"},
    "tests": {".py"},
    "scripts": {".py"},
}
BAD = re.compile(
    r"(?i)(?:sk-proj-[a-z0-9_\-]{16,}|hf_[a-z0-9]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN [^-\n]*PRIVATE KEY|"
    r"/(?:Users|home|workspace|private/tmp)/[^/\s]+/|@ssh\.runpod\.io|\?token=[^&\s]{10,}|"
    r"github_pat_[A-Za-z0-9_]{16,}|ghp_[A-Za-z0-9]{20,})"
)


def collect():
    files = {name: ROOT / name for name in TOP}
    for folder, suffixes in ALLOWED.items():
        for p in (ROOT / folder).rglob("*"):
            if p.is_symlink():
                raise ValueError(f"Symlink: {p.name}")
            rel = p.relative_to(ROOT)
            if folder == "configs" and p.name.endswith(".local.json"):
                continue
            if "__pycache__" in rel.parts or any(v.endswith(".egg-info") for v in rel.parts):
                continue
            if p.is_file():
                if p.suffix not in suffixes or p.name.startswith("."):
                    raise ValueError(f"Unlisted: {rel}")
                files[rel.as_posix()] = p
    contents = {}
    for name, path in sorted(files.items()):
        if path.is_symlink() or path.stat().st_size > 1_000_000:
            raise ValueError(f"Invalid file: {name}")
        data = path.read_bytes()
        if name == "assets/overview.png":
            # Only the reviewed rendering of the paper's Figure 1 is distributable.
            if hashlib.sha256(data).hexdigest() != "d936e9ac7c31e149fec27a57896d836ab5f7dcc2855c08f7ce1f45290f10e0d7":
                raise ValueError("Unreviewed method figure")
        elif BAD.search(data.decode("utf-8")):
            raise ValueError(f"Review possible credential or host path in {name}")
        contents[name] = data
    return contents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    entries = collect()
    entries["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in entries.items()
    ).encode()
    with zipfile.ZipFile(args.out, "x") as archive:
        for name, data in entries.items():
            info = zipfile.ZipInfo("REACT/" + name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    print(len(entries), "entries", hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
