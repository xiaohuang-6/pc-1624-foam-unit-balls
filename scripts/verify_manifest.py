#!/usr/bin/env python3
"""SHA-256 manifest builder & verifier for PC-1624."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

if getattr(sys.flags, "optimize", 0) != 0:
    sys.stderr.write("ERROR: refusing optimized Python (-O / PYTHONOPTIMIZE)\n")
    sys.exit(2)


EXCLUDE_PARTS = {".git", "__pycache__", "manifest.json"}
EXCLUDE_SUFFIX = {".pyc", ".pyo"}


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def iter_files(repo: Path) -> list[Path]:
    out = []
    for p in sorted(repo.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo)
        if any(part in EXCLUDE_PARTS for part in rel.parts):
            continue
        if p.suffix in EXCLUDE_SUFFIX:
            continue
        out.append(rel)
    return out


def main() -> None:
    mode = sys.argv[1]
    repo = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
    mpath = repo / "manifest.json"
    if mode == "build":
        entries = {}
        for rel in iter_files(repo):
            entries[rel.as_posix()] = file_sha256(repo / rel)
        mpath.write_text(json.dumps({"schema": "pc-manifest/1", "files": entries}, indent=2, sort_keys=True) + "\n")
        print(f"MANIFEST_BUILT {len(entries)} files")
    elif mode == "verify":
        if not mpath.exists():
            sys.stderr.write("MANIFEST_ERR: missing manifest.json\n")
            sys.exit(1)
        data = json.loads(mpath.read_text())
        expected = data["files"]
        actual = {rel.as_posix(): file_sha256(repo / rel) for rel in iter_files(repo)}
        if set(expected.keys()) != set(actual.keys()):
            missing = sorted(set(expected) - set(actual))
            extra = sorted(set(actual) - set(expected))
            sys.stderr.write(f"MANIFEST_ERR: file set mismatch missing={missing} extra={extra}\n")
            sys.exit(1)
        bad = [k for k in sorted(expected) if expected[k] != actual[k]]
        if bad:
            sys.stderr.write(f"MANIFEST_ERR: sha256 mismatch on {bad}\n")
            sys.exit(1)
        print(f"MANIFEST_OK {len(expected)} files")
    else:
        sys.exit(2)


if __name__ == "__main__":
    main()
