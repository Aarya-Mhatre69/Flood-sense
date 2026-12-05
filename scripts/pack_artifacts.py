"""
Pack the files the API needs at runtime (served checkpoints + city graphs) into one archive for deployment.

    python scripts/pack_artifacts.py            # -> dist/floodsense-artifacts.tar.gz + its sha256

Upload the archive somewhere the server can download it over https (for example a GitHub release asset), then
start the container with ARTIFACT_URL=<that url> and ARTIFACT_SHA256=<printed hash>; scripts/fetch_artifacts.py
verifies and unpacks it into data/graph. Only served files are packed: candidates (*.gnn.pt, *.mlp.pt,
model_weights_*.pt) stay local.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRAPH = ROOT / "data" / "graph"


def served_files() -> list[Path]:
    files = []
    if (GRAPH / "model_weights.pt").is_file():
        files.append(GRAPH / "model_weights.pt")
    files += sorted(GRAPH.glob("*.model.pt"))
    for npz in sorted(GRAPH.glob("*.npz")):
        files += [npz] + ([npz.with_suffix(".json")] if npz.with_suffix(".json").is_file() else [])
    return files


def main() -> None:
    files = served_files()
    if not files:
        raise SystemExit("nothing to pack: data/graph has no served checkpoint or graph")
    out = ROOT / "dist" / "floodsense-artifacts.tar.gz"
    out.parent.mkdir(exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for f in files:
            info = tar.gettarinfo(str(f), arcname=f.name)
            info.uid = info.gid = 0; info.uname = info.gname = ""; info.mtime = 0   # no local user details
            with open(f, "rb") as fh:
                tar.addfile(info, fh)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    (out.with_suffix(".sha256")).write_text(f"{sha}  {out.name}\n")
    print(json.dumps({"archive": out.relative_to(ROOT).as_posix(), "bytes": out.stat().st_size, "sha256": sha,
                      "files": [f.name for f in files]}, indent=1))


if __name__ == "__main__":
    main()
