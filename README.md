# Qwenraco · Can we teach Qwen Kamtok by editing its weights?

We tried to turn [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) into an offline English-to-Cameroonian-Pidgin translator without fine-tuning. We found that direct weight edits could change how the model used words like *go* and *fit* on unseen sentences. **It still dropped important details and sometimes reversed the meaning.**

[Read the experiment story](BLOG.md) · [Reproduce the run](REPRODUCE.md) · [Explore all 192 test pairs](experiment/direct/comparison.csv)

| What we gave the model | What it returned |
|---|---|
| My sister will bring the food tomorrow. | Ma sister go bring the food tomorrow. |
| My sister will not bring the food tomorrow. | Ma sister go no bring the food tomorrow. |
| We paid two thousand francs for the fish. | Two thousand francs for the fish. |

The price survived. Who paid? That disappeared. These are [everyday checks](experiment/direct/everyday-output.txt) we ran after selecting the model, separate from the scored test.

## What we changed

Inspired by [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), we used 25,158 pairs from [Turaco’s English–Kamtok corpus](https://huggingface.co/datasets/turaco-research/Turaco-NLLB-mt-en-wes-cleaned-dataset) to find associations between English and Pidgin tokens. We used those associations to edit the matrix Qwen uses to read and predict tokens. We also changed how the model stops and edited 19 feed-forward layers to help it stay close to the source.

We used no gradient updates, LoRA or fine-tuning. At inference, the edited model receives only the English sentence and a line break.

## What worked on unseen sentences?

We compared [29 edits](experiment/direct/development.txt) on 48 validation pairs, froze one candidate, then evaluated it on 192 held-out pairs. Higher scores are better in both columns.

| System | Mean sentence chrF | Added-word F1 |
|---|---:|---:|
| Original Qwen, English sentence only | 13.40 | 1.09 |
| Original Qwen, explicitly asked to translate | 26.28 | 0.78 |
| Stopping and feed-forward edits only | 20.34 | 0.22 |
| Same edits with shuffled word associations | 18.42 | 1.11 |
| **Qwenraco** | **21.36** | **9.74** |
| Copy the English input unchanged | 27.70 | 0.00 |

**Copying won on chrF**, which measures character overlap. English and Kamtok share vocabulary, and this corpus contains many repeated names and Bible references. We also measured how well each system produced words present in the reference but absent from the source. Qwenraco did best on that measure, yet recovered only 168 of 2,518 reference additions.

Neither metric establishes fluency or cultural authenticity. We haven’t had the outputs independently evaluated by Cameroonian Pidgin speakers. This is a research prototype and can’t be relied on for translation.

## Reproduce the experiment

### 1. Check the scores on CPU

With Python 3.12 and Git, run the following in a Bash-compatible shell. This recomputes the scores and confidence intervals from saved predictions without downloading Qwen or the full dataset.

```bash
git clone https://github.com/turaco-research/qwenraco.git
cd qwenraco
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/check.py --scores
```

### 2. Build the model and translate offline

We tested the model on Apple Silicon with Metal and MLX. Continue in the same environment. Allow several GB for the original and modified checkpoints.

```bash
python -m pip install -r requirements.txt
python scripts/inputs.py --group model
(cd experiment && PYTHONPATH=. python direct/build.py)
python scripts/check.py --weights
python experiment/direct/translate.py 'My sister will bring the food tomorrow.'
```

The build uses our archived statistics. Once built, the translator runs offline. The checkpoint folder retains its original experiment name, `Kamtok-Direct`.

### 3. Replay all 29 edits from the source data

With the full requirements installed, run the following from the repository root.

```bash
python scripts/inputs.py
TRIALS=1 bash scripts/replay.sh
```

Each replay writes to a new folder under `runs/`. For a shorter run that rebuilds only the selected edit, omit `TRIALS=1`. See [the reproduction guide](REPRODUCE.md) for input checksums, local caches and expected results.

## Research materials

- [Research report](REPORT.md) and [methods](METHODS.md) cover the controls, failed edits and limitations.
- [Weight-editing code](experiment/direct/edit.py), [embedding changes](experiment/mt_focus.py) and [offline inference](experiment/direct/translate.py) implement the experiment.
- [Blind review page](experiment/direct/review.html) lets reviewers compare outputs in random order. Download the file and open it locally.
- [Sources and attribution](SOURCES.md) · [Citation](CITATION.cff) · [MIT license](LICENSE)

If you speak Kamtok, we’d welcome [feedback on a translation](https://github.com/turaco-research/qwenraco/issues). Include the English sentence, your preferred wording and what the model missed.
