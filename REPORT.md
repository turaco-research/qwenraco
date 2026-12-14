# Can weight edits program a Kamtok translator?

**Some word choices transferred to unseen sentences. Reliable translation did not.** The offline model improved on raw Qwen but lost to both instructed Qwen and a verbatim copy on the principal metric. Its best-scoring sentence changed who did what. This is a research checkpoint, unsuitable for translation without human review.

[Run it](REPRODUCE.md) · [Methods and research review](METHODS.md) · [Review blinded outputs](experiment/direct/review.html) · [All comparisons](experiment/direct/comparison.csv) · [Statistical results](experiment/direct/test-results.json)

## Frozen test of 192 previously unseen pairs

Higher is better for the first three columns. The last two count sentences. Added-word F1 discounts words already present in English and does not check word order.

| System | Mean chrF | Corpus chrF | Added-word F1 | Exact copies | Hit limit |
|---|---:|---:|---:|---:|---:|
| Original Qwen, raw English | 13.40 | 14.43 | 1.09 | 0 | 192 |
| Original Qwen, explicit task | 26.28 | 26.89 | 0.78 | 81 | 7 |
| Return the English input | 27.70 | 28.33 | 0 | 192 | — |
| Internal and stopping edits only | 20.34 | 21.05 | 0.22 | 44 | 2 |
| Same with shuffled lexical associations | 18.42 | 18.90 | 1.11 | 3 | 14 |
| **Complete weight edit** | **21.36** | **21.65** | **9.74** | **4** | **8** |

The original has no task signal on raw English. The identical-input comparison gives the edit a large advantage. Even taking only the first line of original output scores 13.54. The secondary instructed comparison gives the original model a clear task. Copying is unusually competitive because English words, names, quotations and verse numbers overlap heavily.

- The full edit gained **7.95 chrF** against raw Qwen (paired 95% interval +6.24 to +9.75), but lost 4.92 against instructed Qwen (−6.74 to −3.11) and 6.34 against copying (−8.00 to −4.74). It beat copying on only 57 of 192 sentences and returned three empty strings.
- Removing lexical changes left most of the raw gain intact. The lexical component added 1.02 chrF (−0.09 to +2.17) and **9.53 added-word F1** (+8.01 to +11.18) over that control. Against shuffled associations, the full edit gained 2.94 chrF (+1.57 to +4.32). This supports an alignment effect on vocabulary. It does not show that the grammar of Kamtok was acquired.
- The edited model matched 168 of 2,518 reference additions among 930 output additions. Precision was 18.06% and recall 6.67%. There are legitimate alternatives to any single reference, but this coverage is low.
- [Exploratory check](experiment/direct/robustness.json) found no normalized train matches on either side. For the 76 sentences sharing no contiguous four-word English sequence with training, the edit scored 21.57 chrF and 8.53 added-word F1. The shuffled control scored 18.55 and 0.58. Copying still scored 26.88 chrF. This is evidence of limited transfer within one domain. Pretraining exposure is unknown.
- [Word audit](experiment/direct/markers.json) restricted the added words to forms appearing at least 100 times in target training text and at least 10 × (English count + 1). The edit matched 113 occurrences versus seven shuffled. It matched “fit” 21 times. It added “no” 110 times against just 30 in references, with only 13 matching by sentence. An unneeded negative can reverse meaning.

## What the outputs reveal

These examples were selected after scoring. Pair numbers follow [the evaluation CSV](experiment/direct/comparison.csv).

| Pair | English | Original with instruction | Edited | Interpretation |
|---|---|---|---|---|
| 48 | Jehovah will swallow it up forever! | Jehovah will swallow it up forever! | Jehovah go swallow it up forever! | The reference also uses “go” but continues with “swallow-am all all”. |
| 65 | And no wonder! In many religions, one man or one woman acts as leader, or chief. | Copies the input | In plenty religions, one man or one woman acts as leader, or chief. | Introduces “plenty” as in the reference, loses the opening and retains English structure. |
| 3 | (b) Why did Jesus ' disciples really need his warning? | (b) Why did Jesus' disciples really need his warning? | (c) Which is the significance of the sign of the cross? | Invents a different question. |
| 139 | Unlike Rehoboam, we will remain steadfast in true worship. - Jude 20, 21. | Like Rehoboam, we will stay true to our worship. | Rehoboam is some character say go remain steadfast in true worship. - Jude 20, 21. | Both lose the contrast. The edit gives the action to Rehoboam. This was its highest chrF. |

A separate [everyday check](experiment/direct/everyday.txt) used the actual [offline outputs](experiment/direct/everyday-output.txt) after selection. “My sister will bring the food tomorrow.” became “Ma sister go bring the food tomorrow.” Changing sister to brother preserved the substitution. Negating the sentence produced “Ma sister go no bring the food tomorrow.” Yet “The children cannot go to school today.” stayed English. Both sentences about paying for fish lost “We paid”. These 12 authored examples have no independent gold labels. No native-speaker review has been conducted. Neither the corpus nor these probes validate cultural authenticity or distinguish Cameroonian usage from related varieties.

## Decision and reproducibility

I ran this experiment with [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and [Turaco’s cleaned parallel corpus](https://huggingface.co/datasets/turaco-research/Turaco-NLLB-mt-en-wes-cleaned-dataset). I fixed the split and raw baseline before editing. The [29 validation trials](experiment/direct/development.txt) included a failed EOS intervention, bilingual and English repetition contrasts, attention gains, query edits and tied embedding changes. Allowing a 0.6-strength repetition contrast at all four position types plus lexical transport gave the highest validation chrF at 21.99. The largest added-word F1 was 11.23 from another candidate. The selected model kept the original attention weights. Its language-specific signal came from the parallel-corpus embedding changes. The MLP contrast used only English.

The [selected edit](evidence/edit.json) changed 57,715,151 BF16 entries (6.61% of all archived parameters), across 19 MLP output matrices and the tied embedding. No gradient updates, weight optimization loops, adapters or inference-time examples were used. All 48 validation records matched after reload. Independent binary reconstruction produced the same SHA-256. The study is a single-model, single-corpus test. It gives no evidence that weight programming can replace conventional adaptation at production quality. A decisive follow-up would compare against a trained baseline under blinded Cameroonian speaker assessment, with independent everyday and regional material emphasizing polarity, tense and argument roles. No conventional training was performed here.
