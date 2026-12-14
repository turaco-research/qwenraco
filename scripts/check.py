"""Audit the archived run without loading Qwen or writing to the archive."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "experiment"
DIRECT = RUN / "direct"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((DIRECT / (name + ".json")).read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(full=False):
    for manifest in ("lock", "baseline", "freeze"):
        for line in (DIRECT / f"{manifest}.sha256").read_text().splitlines():
            expected, name = line.split()
            if name.startswith("model/") and not full:
                continue
            check(sha(RUN / name) == expected, f"{manifest}: changed {name}")
    check(len(read("test")) == 192 and len(read("validation")) == 48, "split size")
    selected = (DIRECT / "selected.txt").read_text().strip()
    check(
        read("reload-validation") == read(f"stop{selected}-validation"),
        "export discrepancy",
    )
    meta = json.loads((ROOT / "evidence/edit.json").read_text())
    check(
        meta["candidate"] == selected
        and sum(meta["tensors"].values()) == meta["changed"],
        "edit manifest",
    )
    if full:
        actual = DIRECT / "Kamtok-Direct"
        check(
            sha(next(actual.glob("model*.safetensors"))) == meta["modified"],
            "weight mismatch",
        )
    print(
        "Verified archived locks, sample sizes, selection and reload records.",
        flush=True,
    )


def scores():
    from sacrebleu.metrics import CHRF

    metric = CHRF()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        target = work / "direct"
        target.mkdir()
        for split in ("validation", "test"):
            source = read(split)
            count = 0
            for path in DIRECT.glob(f"*-{split}.json"):
                if path.name.startswith(".") or path.name.startswith("reload-"):
                    continue
                count += 1
                rows = json.loads(path.read_text())
                check(len(rows) == len(source), path.name)
                for gold, row in zip(source, rows):
                    check(all(row[k] == gold[k] for k in ("src", "a")), path.name)
                    score = metric.sentence_score(row["pred"], [row["a"]]).score
                    check(math.isclose(score, row["chrf"], abs_tol=1e-8), path.name)
                shutil.copyfile(path, target / path.name)
            check(count == (30 if split == "validation" else 5), f"{split} run count")
            subprocess.run(
                [sys.executable, "-m", "direct.analysis", split],
                cwd=work,
                env={**os.environ, "PYTHONPATH": str(RUN)},
                check=True,
            )
            observed = json.loads((target / f"{split}-results.json").read_text())
            check(observed == read(f"{split}-results"), f"{split} results differ")
    print(
        "Recomputed all sentence scores, summary tables and paired bootstrap intervals."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", action="store_true", help="Check both local checkpoints"
    )
    parser.add_argument(
        "--scores", action="store_true", help="Requires the analysis dependencies"
    )
    args = parser.parse_args()
    verify(args.weights)
    if args.scores:
        scores()
