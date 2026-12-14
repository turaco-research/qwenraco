# Qwenraco

**Can we teach a small model to translate English into Cameroonian Pidgin English by editing its weights directly?**

A Turaco Research experiment with Qwen3.5-0.8B. The edits transferred some word choices to unseen sentences. They also dropped clauses, changed who did what and sometimes introduced a negative. **This checkpoint is experimental and unreliable for translation.**

[Read the first-person story](BLOG.md) · [Research report](REPORT.md) · [Methods](METHODS.md) · [Reproduce the run](REPRODUCE.md) · [Sources](SOURCES.md)

## What happened

We tested 29 edits on 48 validation sentences, froze one candidate, and compared it on 192 held-out pairs. The edited model received the English source and a newline. All generation used greedy decoding with a 64-token limit.

| System | Mean sentence chrF ↑ | Added-word F1 ↑ |
|---|---:|---:|
| Original Qwen, raw source | 13.40 | 1.09 |
| Original Qwen, explicit translation request | 26.28 | 0.78 |
| Stopping and internal edits alone | 20.34 | 0.22 |
| With shuffled word associations | 18.42 | 1.11 |
| **Qwenraco** | **21.36** | **9.74** |
| Copy English unchanged | 27.70 | 0.00 |

Copying beat every model on character overlap. Added-word F1 discounts words already present in English, but ignores word order and meaning. The full edit recovered only 168 out of 2,518 reference additions. No independent Cameroonian speaker panel has evaluated these outputs.

## What changed

We used [25,158 parallel training pairs](SOURCES.md) for token statistics. On 96 training probes we inspected attention and measured how the network behaves when repeating English text. The final candidate changed the shared input/output embedding and 19 feed-forward projections. Attention edits were tested and discarded. There was no fine-tuning, gradient update, LoRA, runtime dictionary or example prompting at inference.

**Qwenraco** is the public project name. **Kamtok-Direct** is the original checkpoint directory. The frozen candidate is `0.6_echo_full_lex`.

## Start here

- **Readers** can inspect [all 192 translations](experiment/direct/comparison.csv), [the 29 trials](experiment/direct/development.txt) and [paired confidence intervals](experiment/direct/test-results.json).
- **Reviewers** can download [the blind comparison](experiment/direct/review.html) and open it locally. It compares instructed Qwen and the edit. The page sends no ratings anywhere.
- **Researchers** can [verify the results on CPU or build the model on Apple Silicon](REPRODUCE.md). Git contains the code, data samples, activation summaries and evaluation records. The full model and raw corpus are fetched separately.
- **Developers** can start with [the actual edits](experiment/direct/edit.py), [embedding transformation](experiment/mt_focus.py), [checkpoint export](experiment/direct/build.py) and [offline inference](experiment/direct/translate.py).

This is a single-model study of a corpus rich in religious text. We did not compare against a conventionally trained translator. See [provenance and attribution](SOURCES.md) before reusing any material.
