# Reproduce Qwenraco

Run commands from the repository root with Python 3.12. Choose the scope you need. The archival record is under `experiment/`. The full rerun uses a fresh directory under `runs/`.

## 1. Audit without a model

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python scripts/check.py
python -m pip install -r requirements-analysis.txt
python scripts/check.py --scores
```

The first check uses the standard library. It verifies the recorded split, baseline and selection hashes for files distributed in Git. The second recomputes each sentence score from saved text, checks the 29 trials against the baseline, and rebuilds the summary tables and paired bootstrap intervals in a temporary directory. It uses no GPU, model or raw training corpus. These checks establish internal consistency. A local checksum cannot establish when someone first viewed an output.

## 2. Build the frozen candidate and translate

Tested with Python 3.12 on an Apple Silicon Mac with Metal access. Use the same virtual environment as above. If you skipped the audit, create and activate the environment first.

```bash
python -m pip install -r requirements.txt
python scripts/inputs.py --group model
(cd experiment && PYTHONPATH=. python direct/build.py)
python scripts/check.py --weights
python experiment/direct/translate.py 'My sister will bring the food tomorrow.'
```

The input script downloads the original Qwen files at a pinned revision, checks SHA-256 and refuses to replace mismatches. Allow several GB for the base and modified checkpoints. The build reuses the archived activation summaries and corpus counts. It creates `experiment/direct/Kamtok-Direct/` and refuses to overwrite an existing checkpoint. The weight check compares both model files against the [original manifest](evidence/edit.json). Different numeric libraries can change BF16 rounding.

On the reference machine the last command printed `Ma sister go bring the food tomorrow.` The model runs offline once the dependencies and checkpoint exist. For a portable copy, put `translate.py` beside the entire `Kamtok-Direct/` folder. Pipe one sentence per line for multiple inputs. Greedy outputs can differ between batched and individual runs.

## 3. Recompute the statistics and evaluation

Use the full requirements above. Download both pinned inputs or use an existing local directory containing `model/` and `data/{train,validation,test}.parquet` by adding `--cache /path/to/inputs` to the input command.

```bash
python scripts/inputs.py
bash scripts/replay.sh
```

For all development interventions, replace the second command with `TRIALS=1 bash scripts/replay.sh`. This includes the five trials with the incorrect stop ID. The default reruns the baseline, probes, counts, selected edit, export, reload comparison, held-out systems and diagnostics. Both modes use the recorded selection. The published test set is now public. Use a fresh holdout for future tuning.

The replay uses the archived prior-sample exclusions, regenerates the 96 training probes for comparison, checks split hashes, then creates new baseline and selection manifests. The copied scripts assume the replay root as working directory. The shared input model is read through a symlink. Results are written to the printed run directory. Compare its `direct/test-results.json` to [the archived results](experiment/direct/test-results.json). The original harness uses Python assertions for some checks. Run without Python optimisation flags.

## File guide

| Path | Role |
|---|---|
| [inputs.json](scripts/inputs.json) | Pinned file checksums |
| [protocol.md](experiment/direct/protocol.md) and [selection](experiment/direct/freeze.sha256) | Original plan and freeze record |
| [setup_data.py](experiment/direct/setup_data.py) | Deduplication, sampling and length filters |
| [echo.py](experiment/direct/echo.py) and [heads.py](experiment/direct/heads.py) | Repeated English measurements and attention rankings |
| [mt_geometry.py](experiment/mt_geometry.py), [mt_edit.py](experiment/mt_edit.py), [mt_focus.py](experiment/mt_focus.py) | Training corpus statistics and lexical transport |
| [final.py](experiment/direct/final.py) and [analysis.py](experiment/direct/analysis.py) | Comparison systems, sentence metrics and resampling |

The original helpers retain unused branches from earlier pilots, including a published-patch control. Those branches are outside this run. The replay script enumerates the exact variants and needs no external patch.
