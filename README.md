# Qwenraco, or how I lost to copy and paste

*I tried to teach a small language model Cameroonian Pidgin English by editing its weights directly.*

**Turaco Research · 14 December 2026**

I gave the model a sentence.

> My sister will bring the food tomorrow.

It came back with this.

> Ma sister go bring the food tomorrow.

So I changed one thing. My sister **will not** bring the food tomorrow.

> Ma sister go no bring the food tomorrow.

This is the point where I could have taken a screenshot, put it on the internet and told you that I’d taught a language model Pidgin without fine-tuning it.

I’m glad I kept going.

A few lines later, I gave it “We paid two thousand francs for the fish.”

> Two thousand francs for the fish.

I tried five thousand. The price went up. The people who paid for the fish were still missing.

## Where the idea came from

I’d been reading [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) by Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab. In [one of their experiments](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math), an AI system investigated a small Qwen model that kept getting stuck while solving maths problems. It identified parts of the network involved in repetition and edited the weights directly.

One detail in [the research logs](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/final_answer.md) stuck with me. Of 579 practice problems the edit rescued, 576 had previously run out of room to finish.

That made me wonder how much of the model’s ability was already there. If you can help a model finish a calculation it knows how to do, what happens when you ask it to produce a language it may barely know?

At Turaco Research, I had a very specific language in mind. Cameroonian Pidgin English, also called Kamtok.

I called the experiment **Qwenraco**. Qwen plus Turaco. I’m keeping the name.

## The rules I gave myself

I picked [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), the same small model from the maths experiment. I wanted something I could run offline on a laptop.

I worked with Codex to inspect the model, implement the edits and run the comparisons. No fine-tuning, LoRA, backpropagation or gradient updates. Once I exported the model, it would get an English sentence and a line break. No translation instruction, examples or dictionary.

I did use data. Quite a lot of it.

The [Turaco English–Cameroon Pidgin dataset](https://huggingface.co/datasets/turaco-research/Turaco-NLLB-mt-en-wes-cleaned-dataset) gave me 25,158 training pairs to study. I used 48 separate sentences to compare 29 candidate edits. I reserved another 192 pairs for the final test and recorded the original model’s answers before changing any weights.

There’s an important distinction here. I avoided the usual training process. I still used bilingual examples to decide what to change, and I still picked a winner by looking at validation scores.

## The same attention head, a different problem

My favourite part of this experiment involved a piece of the model called layer 15, head 7.

In [one of the original runs](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p25c/final_answer.md), the researchers’ system switched that attention head off. It helped Qwen break out of repetitive loops.

I had the opposite concern. When you translate a sentence, there are things you desperately want the model to copy. A person’s name. A town. The price of the fish.

I repeated English passages and measured where the model looked as it predicted the second copy. Out of the full-attention heads I checked, the strongest match was **layer 15, head 7**. On average, it put about 88.5% of its attention on the corresponding token in the first copy.

So I tried turning it up.

Sometimes more of the sentence survived. Sometimes the model got stuck repeating itself again. The version I eventually kept left the attention weights alone.

## What actually went into the model

Three changes made it into the final file.

First, I gave the model a better way to **stop**. With plain English as input, the original model ran into the 64-token limit on every validation sentence. I changed the weight vector for the stop token to resemble the one for a line break. I even got the stop token wrong on my first attempt. The model printed an end marker and carried right on talking.

Second, I measured how the network behaved when it was already in the middle of repeating English text. I used those differences to change what 19 of its feed-forward layers wrote back into the network. The idea was to keep the answer close to the source. This part used English alone.

Third, I looked for **word associations across languages**. When an English token appears in one sentence, which tokens turn up unusually often in the paired Pidgin sentence? Are they in roughly the same place? Are they whole words or just pieces?

I used those associations to move some of the model’s word vectors closer together. One example was “can” and “fit”. The model uses the same matrix to read tokens and to decide what to say next. That gave me a way to influence both with a single edit. It also meant a change I made to help the model say something could interfere with how it understood the next word.

## The result I nearly misunderstood

Here’s what happened on the 192 sentences I’d put aside.

| System | Sentence chrF ↑ | Added-word F1 ↑ |
|---|---:|---:|
| Original Qwen, plain English input | 13.40 | 1.09 |
| Original Qwen, asked to translate | 26.28 | 0.78 |
| Qwenraco | 21.36 | 9.74 |
| Copy the English sentence unchanged | **27.70** | 0.00 |

The first column measures how closely strings of characters match the reference translation. Higher is better. By that measure, **I lost to copy and paste**.

English and Kamtok share words. This collection also has a lot of Bible passages, names and verse numbers. You can pick up quite a few points by leaving those alone. And the original model, given just a sentence, had no way of knowing I wanted a translation. Beating that baseline was a low bar.

I went back and read the edited model’s highest-scoring answer.

> **English**<br>
> Unlike Rehoboam, we will remain steadfast in true worship. - Jude 20, 21.
>
> **Corpus reference**<br>
> We no go be like Rehoboam, instead we go remain for true worship. - Jude 20, 21.
>
> **Qwenraco**<br>
> Rehoboam is some character say go remain steadfast in true worship. - Jude 20, 21.

Read the first two words of the English again. *Unlike Rehoboam.*

The model kept the name, the verse and much of the wording. Then it gave Rehoboam the very action the speaker was contrasting with him.

## Did the bilingual data make any difference?

I wanted to know whether the model was doing anything beyond producing shorter English sentences. That’s what the second column tries to measure.

I crossed out the words already present in the English input, once in the reference and once in the model’s output. Then I checked how many of the remaining words matched, counting repetitions. Added-word F1 rewards finding the reference words and penalises introducing unrelated ones.

With the stopping and internal edits alone, the score was **0.22**. With scrambled associations, it was **1.11**. With the bilingual associations intact, it reached **9.74**.

That’s the result I’d build on. It held up in a smaller check on 76 sentences that shared no four-word sequence with the training English. The edited model scored 8.53 there, compared with 0.58 for the scrambled version.

It’s also worth putting that 9.74 in perspective. Across the full test, the model recovered only **168 of 2,518** reference word additions. It introduced “no” 110 times, and just 13 of those occurrences matched a reference addition in the same sentence. Getting negation right in the example about my sister suddenly felt a lot less reassuring.

## Where I’d go next

I’d start with a small set of everyday conversations written and evaluated by Cameroonian Pidgin speakers. I’d pair sentences where one detail changes. Who paid whom? Has the bus left, or is it about to leave? Did somebody say they could come, or that they couldn’t?

I’d have people judge the answers without knowing which model produced them. I’d also want a conventionally trained model in that comparison. I left training out of this experiment deliberately, so I can’t tell you how close this approach gets to it.

For now, I have evidence that direct weight edits can transfer some word choices to sentences the editing process never saw. I don’t have evidence that the result speaks natural, culturally authentic Kamtok. No independent speaker panel has reviewed it.

For the next version, I already have my first question. Who paid for the fish?

---

### Read the research

- [Research report](REPORT.md) and [methods, equations and sources](METHODS.md)
- [Every held-out answer](experiment/direct/comparison.csv) and [all 29 validation runs](experiment/direct/development.txt)
- [Rebuild the model or check the scores](REPRODUCE.md)
- [Original Weight-Space Programming logs](https://github.com/RikiyaT/lm_understand-logs) and [dataset provenance](SOURCES.md)

---

## Project files

[Standalone Markdown article](BLOG.md) · [License](LICENSE) · [Citation](CITATION.cff)

**Qwenraco** is the public project name. **Kamtok-Direct** is the original checkpoint directory. The frozen candidate is `0.6_echo_full_lex`. This is an experimental checkpoint. It can change the meaning of a sentence and is unreliable for translation.

- **Readers** can inspect [all 192 translations](experiment/direct/comparison.csv), [the 29 trials](experiment/direct/development.txt) and [paired confidence intervals](experiment/direct/test-results.json).
- **Reviewers** can download [the blind comparison](experiment/direct/review.html) and open it locally. It compares instructed Qwen and the edit. The page sends no ratings anywhere.
- **Researchers** can [verify the results on CPU or build the model on Apple Silicon](REPRODUCE.md). Git contains the code, data samples, activation summaries and evaluation records. The full model and raw corpus are fetched separately.
- **Developers** can start with [the actual edits](experiment/direct/edit.py), [embedding transformation](experiment/mt_focus.py), [checkpoint export](experiment/direct/build.py) and [offline inference](experiment/direct/translate.py).

This is a single-model study of a corpus rich in religious text. We did not compare against a conventionally trained translator. See [provenance and attribution](SOURCES.md) before reusing any material.
