# Original run archive

Start with the [research report](../REPORT.md) and [reproduction guide](../REPRODUCE.md). These files preserve the original run names for hash verification. Use [the replay script](../scripts/replay.sh) to write new results in isolation.

- `data/probe.json` contains 96 pairs from training. The other sample JSON files in `data/` and `translation/` supply previous study exclusions only. They are reduced to English and WES fields. The regenerated splits match both original hashes.
- `translation/counts.npz` and `translation/whole.npy` contain statistics computed from the 25,158 training pairs.
- `direct/*-validation.json` contains the original baseline, 29 interventions and one reload check. The first five candidate names lack the corrected `stop` prefix. See [the trial key](../METHODS.md#later-interventions).
- `direct/*-test.json` holds generated answers for raw Qwen, instructed Qwen, the structural control, the shuffled control and Qwenraco. [The CSV](direct/comparison.csv) also includes copying and first-line controls.
- `direct/heads.json` rows contain selectivity, zero-based layer, zero-based head, aligned mass, left-offset mass and right-offset mass.
- `direct/states.npy` and `direct/echo.npy` hold mean measurements for bilingual and English-repeat probes, respectively. Their axes index condition, layer, position group and concatenated features. See [probe.py](direct/probe.py) and [echo.py](direct/echo.py).
- `direct/anchor.npz` is used only by exploratory query edits. [The frozen selection](direct/selected.txt) leaves attention weights untouched.

Some archive helpers have older pilot branches. Only the paths invoked by the replay script belong to the published run. The review page is a tool for collecting future ratings. This repository contains no native-speaker ratings.
