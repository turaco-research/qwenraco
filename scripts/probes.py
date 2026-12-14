"""Recreate the 96 historical training probes from the pinned training split."""

import json
from pathlib import Path
import random
import re
import pyarrow.parquet as pq

data = Path(__file__).resolve().parents[1] / "experiment/data"
rows = pq.read_table(data / "train.parquet", columns=["eng", "wes"]).to_pylist()
random.Random(65021).shuffle(rows)
pairs = []
seen = set()
for row in rows:
    a, b = row["eng"], row["wes"]
    if not (5 <= len(a.split()) <= 16 and 5 <= len(b.split()) <= 23):
        continue
    if a[-1] not in ".?!" or b[-1] not in ".?!" or re.search(r'[0-9"()\[\]]', a + b):
        continue
    keys = {re.sub(r"\W", "", s.casefold()) for s in (a, b)}
    if keys & seen:
        continue
    seen.update(keys)
    pairs.append([a, b])
    if len(pairs) == 96:
        break
if pairs != json.loads((data / "probe.json").read_text()):
    raise ValueError("Training probes differ")
print("Matched all 96 training probes.")
