"""
Fetch the trained model + graph artifacts into a directory with sha256 verification.

Nothing is hard-coded: the archive location comes from the environment.

  ARTIFACT_URL      https URL of a .tar.gz / .zip (e.g. a GitHub release asset)
  ARTIFACT_SHA256   expected hex sha256 of that archive (REQUIRED; no check = no install)
  ARTIFACT_DEST     extraction directory (default: data/graph)

The archive may only contain regular files (model_weights.pt, <city>.npz,
<city>.json, ...); absolute paths, '..' and links are rejected.  If
ARTIFACT_URL is unset the script exits 0 with a message: the API still starts
and /readyz reports not-ready until artifacts are present (mount a volume
instead if you prefer).

Usage:  python scripts/fetch_artifacts.py
"""

from __future__ import annotations

import hashlib
import os
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 2 * 1024**3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_name(name: str) -> bool:
    p = Path(name)
    return not (p.is_absolute() or ".." in p.parts or name.startswith(("/", "\\")))


def extract(archive: Path, dest: Path) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                if not _safe_name(info.filename):
                    raise ValueError(f"unsafe path in archive: {info.filename}")
                z.extract(info, dest)
                names.append(info.filename)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if m.isdir():
                    continue
                if not m.isreg() or not _safe_name(m.name):
                    raise ValueError(f"unsafe or non-regular member in archive: {m.name}")
                t.extract(m, dest)
                names.append(m.name)
    else:
        raise ValueError("archive is neither zip nor tar")
    return names


def main() -> int:
    url = os.environ.get("ARTIFACT_URL", "").strip()
    if not url:
        print("ARTIFACT_URL not set: skipping. The API will start but /readyz will report "
              "not-ready until model+graph artifacts are mounted or fetched.")
        return 0
    expected = os.environ.get("ARTIFACT_SHA256", "").strip().lower()
    if len(expected) != 64:
        print("ERROR: ARTIFACT_SHA256 (64 hex chars) is required with ARTIFACT_URL.", file=sys.stderr)
        return 2
    if not url.startswith("https://"):
        print("ERROR: ARTIFACT_URL must be https.", file=sys.stderr)
        return 2
    dest = Path(os.environ.get("ARTIFACT_DEST", ROOT / "data" / "graph"))

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "artifacts.bin"
        total = 0
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                total += len(chunk)
                if total > MAX_BYTES:
                    print("ERROR: download exceeds size limit.", file=sys.stderr)
                    return 2
                f.write(chunk)
        actual = sha256_file(tmp)
        if actual != expected:
            print(f"ERROR: sha256 mismatch (expected {expected}, got {actual}); nothing installed.",
                  file=sys.stderr)
            return 3
        names = extract(tmp, dest)
    print(f"Installed {len(names)} files into {dest}: {', '.join(sorted(names))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
