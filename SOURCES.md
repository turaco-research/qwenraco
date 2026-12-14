# Sources and attribution

**Qwenraco** is an independent Turaco Research experiment. It is not an official Qwen release or a replication of the original mathematics benchmarks. Codex assisted with design, code, execution, analysis and drafting. We did not independently verify the exact editor version. The original authors’ claims about their editor apply to their experiments.

## Research that motivated this work

Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab, [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/), November 2026. We consulted the [research archive](https://github.com/RikiyaT/lm_understand-logs), particularly the following records.

- [Experiment 8 setup, practice data and evaluation](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math)
- [10-pass direction removal](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p10c/final_answer.md), [25-pass attention intervention](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p25c/final_answer.md) and [50-pass MLP intervention](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/final_answer.md)
- [Evaluation excerpt](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/eval/RESULTS_excerpt.md) and [Gemma follow-up](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math/gemma_followup)

The comparison table in [Methods](METHODS.md) summarises their published results. Their archive identifies logs, data and networks as CC BY 4.0 and scripts as MIT. Our selected checkpoint uses no weights from their edit.

## Inputs and changes

| Input | Exact revision and source | Use |
|---|---|---|
| Qwen team, Qwen3.5-0.8B | [2fc06364](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) · [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/LICENSE) | Base BF16 checkpoint. The local exporter modifies tied embeddings and MLP projections, retains the upstream license and writes a notice and change manifest. |
| Turaco Research, cleaned English–Cameroon Pidgin parallel corpus | [b95e28f7](https://huggingface.co/datasets/turaco-research/Turaco-NLLB-mt-en-wes-cleaned-dataset/tree/b95e28f77b36200d7be67a49513457d9c1f1696e) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Training statistics, probes and references. Based on [michsethowusu’s English–Cameroon Pidgin MT560 sentence pairs](https://huggingface.co/datasets/michsethowusu/english-cameroon-pidgin_sentence-pairs_mt560). |

The English and WES excerpts in the articles, logs, JSON, CSV and review page are sampled, filtered, reordered and reformatted derivatives of the corpus above. Its references are distinct from generated predictions. Earlier pilot pairs are included only as split exclusions. The everyday prompts are separate author-created examples without gold translations. WES is the dataset label for Cameroon Pidgin.

## Software and evaluation

- [MLX](https://github.com/ml-explore/mlx) and [MLX-LM](https://github.com/ml-explore/mlx-lm) for Apple Silicon inference and tensor editing.
- [SacreBLEU](https://github.com/mjpost/sacrebleu) for character overlap, based on Maja Popović’s [chrF](https://aclanthology.org/W15-3049/). Added-word F1 is a study-specific diagnostic. It has no speaker-validation claim.
- [Pinned dependencies](requirements.txt) and [input file digests](scripts/inputs.json).

Turaco Research’s software and associated documentation are covered by the [MIT license](LICENSE). The upstream model and dataset retain their respective licenses.
