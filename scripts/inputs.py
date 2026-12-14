"""Fetch only the pinned inputs, or stage a local copy. Always check SHA-256."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17"
DATA = "datasets/turaco-research/Turaco-NLLB-mt-en-wes-cleaned-dataset/resolve/b95e28f77b36200d7be67a49513457d9c1f1696e"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(root, cache, group):
    files = json.loads((ROOT / "scripts/inputs.json").read_text())
    for name, expected in files.items():
        dest = root / name
        kind = name.split("/")[0]
        if group not in ("all", kind):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if digest(dest) != expected:
                raise ValueError(f"Existing file has wrong digest: {dest}")
            continue
        remote = (
            f"{MODEL}/{dest.name}"
            if kind == "model"
            else f"{DATA}/data/{dest.stem}-00000-of-00001.parquet"
        )
        print(f"Preparing {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            path = Path(temp) / dest.name
            if cache:
                shutil.copyfile(cache / name, path)
            else:
                with urllib.request.urlopen(
                    f"https://huggingface.co/{remote}", timeout=120
                ) as stream:
                    with path.open("wb") as output:
                        shutil.copyfileobj(stream, output, length=1024**2)
            if digest(path) != expected:
                raise ValueError(f"Unexpected digest for {name}")
            path.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="Local directory with model/ and data/"
    )
    parser.add_argument("--group", choices=["all", "model", "data"], default="all")
    args = parser.parse_args()
    stage(ROOT / "experiment", args.cache, args.group)
