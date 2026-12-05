# Sthiti 2.1 on real models

5 December 2026. One NVIDIA RTX PRO 6000 Blackwell (96 GB), torch 2.15, transformers 5.26, flash-linear-attention
0.6.1. The first sections test 2.1.0; the 2.1.1 sections test what changed (40 fitting steps, preservation as an
option, common words refused as subjects). These runs test the package as it ships: models loaded with plain transformers, facts given one
`sthiti.learn` call at a time, checkpoints written with `save_pretrained` and read back with
`AutoModelForCausalLM.from_pretrained`. Two or three of them shared the GPU at once, so the times are upper bounds.

## Parity with the study

The study's hardest setting (`studies/fact-neurons`, `fair_se_single_q08`): Qwen3.5-0.8B learns 1,000 PopQA facts it
gets wrong, one at a time, each from its single question, at layer 5 with 20 Adam steps and the study's system prompt
and negatives. Here every fact is one `sthiti.learn` call (`run_checks.py`, record in `results/checks/results.json`).

| | sthiti 2.1.0 | the study |
|---|---|---|
| earlier facts, asked in a new wording at the end | **53.0%** | 52.4% |
| facts it already knew, kept (same / other relations) | **98.4% / 99.1%** | 98.1% / 99.1% |
| WikiText perplexity / MMLU after 1,000 facts | 28.92 / 47.3% | 28.94 / 47.5% |
| subjects switched off | 4 | 20 |
| seconds per fact | 1.45 | 1.1 to 1.4 |

Before learning it answered 2.9% of the test wordings. As released, its WikiText perplexity is 28.90 here and 28.89 in
the study; its MMLU is 48.3% here and 47.8% in the study (the kernels differ). Fewer subjects were switched off
because several facts about one name now share that name's two neurons (977 subjects for 1,000 facts); the study gave
every fact its own pair, so two facts about one name collided.

## 2.1.1: forty fitting steps, and why preservation is off by default

The same parity run, with 40 Adam steps per fact and with preservation (`run_checks.py --only_parity --steps 40
--preserve 0` or `--preserve 1 --preserve_weight 16`; records in `results/checks_s40off`, `checks_211`, `checks_ctx`).

| | 2.1.0, 20 steps | **2.1.1, 40 steps** | 40 steps, `preserve=True` | 40 steps, knowing-the-fact variant |
|---|---|---|---|---|
| earlier facts, asked in a new wording at the end | 53.0% | **66.0%** | 26.4% | 37.8% |
| the taught wording | 82.9% | **95.3%** | 82.1% | 68.7% |
| facts it already knew, kept (same / other relations) | 98.4% / 99.1% | 98.0% / 99.1% | 99.6% / 100% | 98.8% / 100% |
| WikiText perplexity / MMLU after 1,000 facts | 28.92 / 47.3% | 28.96 / 47.8% | 28.89 / 47.8% | 28.92 / 47.8% |
| subjects switched off | 4 | 4 | 4 | 4 |
| seconds per fact | 1.45 | 3.64 | 4.08 | 4.29 |

The 40-step runs shared the GPU with six other runs; with one other run beside it, 40 steps took about 2.9 s per fact
(the code-name and WikiBigEdit runs below), against 1.45 s for 20.

Preservation makes the fit leave the model's replies to "Tell me about {subject}." and "What is {subject} known
for?" as they were. When the model has a fact wrong, those replies often carry the wrong answer, so keeping them
keeps the wrong belief, and new wordings fall to 26.4%. The knowing-the-fact variant kept what the model says with
the fact as an earlier turn of the conversation instead; it did better (37.8%) but learned less, and it was removed
(it is in the history of the pull request that added 2.1.1). So 2.1.1 ships 40 steps with preservation off, and
`preserve=True` for the case the next section measures. These runs predate the check that refuses common words as
subjects; with it, one of the 1,000 facts (about "First", which is in 8.8% of ordinary text) would have been refused,
so the 2.1.1 numbers could move by at most 0.1 point.

## A new fact about a subject the model already knows

A subject's neurons switch on at its name, whatever the question, so a new fact can change the model's other answers
about that subject. `run_preserve.py` measures it: of the PopQA facts Qwen3.5-0.8B answers correctly, 230 are about
different subjects named in the question; 200 of those subjects each get a made-up code name ("What is the code name
of Great Expectations?", "Bluefin"), one at a time. Then it asks the code names, the model's own known question about
each same subject, and known questions about the 30 subjects that got nothing; and it counts the code word in those
answers and in "Describe {subject} in one sentence." (records in `results/preserve`).

| setting | taught | known answer about the same subject | code word in that answer | in "Describe" | other subjects (30) | s per fact |
|---|---|---|---|---|---|---|
| 2.1.0: 20 steps | 84.5% | 32.0% | 44.0% | 56.5% | 96.7% | 1.73 |
| 20 steps, preservation weight 0.25 | 84.0% | 36.5% | 39.5% | 51.0% | 96.7% | 2.43 |
| 20 steps, weight 1 | 83.5% | 46.0% | 29.5% | 36.0% | 100% | 2.52 |
| 20 steps, weight 4 | 81.0% | 64.0% | 9.0% | 17.0% | 100% | 2.38 |
| 20 steps, weight 16 | 72.5% | 74.0% | 3.5% | 4.0% | 100% | 2.21 |
| **2.1.1: 40 steps** | 97.0% | **25.0%** | 64.0% | 66.5% | 93.3% | 2.91 |
| 40 steps, weight 4 | 97.0% | 72.5% | 8.0% | 6.5% | 100% | 3.66 |
| **40 steps, weight 16: `preserve=True`** | 97.0% | **80.5%** | 3.5% | 3.0% | 96.7% | 3.66 |
| 40 steps, weight 16, knowing-the-fact variant | 97.0% | 70.0% | 7.0% | 10.0% | 100% | 4.87 |

In 2.1.0, after learning that the code name of Nineteen Eighty-Four is "Juniper", the model answered "Juniper Hill is
the author of Nineteen Eighty-Four"; with preservation it answered George Orwell, and Tokyo stayed the capital of Japan
instead of the Marshall Islands. Stronger fitting makes the leak worse (25.0% kept at 40 steps against 32.0% at 20),
and preservation takes most of it away. Whether a reply begins exactly as before is a poor measure here: wider layers
change bf16 rounding, so on the 30 subjects that got nothing only 57% to 70% of the "Describe" replies matched word
for word; the result files have those numbers and twelve example replies each.

## WikiBigEdit: the same 1,000 facts with each setting

`run_stream.py --n 1000 --rows_from runs/stream_q08`: the first 1,000 facts of the long stream below and its 287
nearby questions, learned with each setting (records in `results/stream_s40off`, `stream_211`, `stream_ctx`).

| setting | taught | rephrased | persona | nearby facts kept | unchanged | MMLU | s per fact |
|---|---|---|---|---|---|---|---|
| 2.1.0: 20 steps (the long stream at 1,000) | 59.5% | 48.6% | 25.4% | 95.1% | 90.2% | | 1.49 |
| **2.1.1: 40 steps** | **91.9%** | **78.5%** | **47.5%** | 94.8% | 89.2% | 46.8% | 2.84 |
| 40 steps, `preserve=True` | 90.2% | 57.0% | 19.3% | 95.8% | 90.6% | 47.0% | 4.47 |
| 40 steps, knowing-the-fact variant | 82.4% | 57.4% | 24.0% | 94.8% | 90.6% | 46.8% | 4.40 |

Forty steps take the reworded questions from 48.6% to 78.5% and WikiBigEdit's persona wordings from 25.4% to 47.5%,
with the nearby facts it knew where they were. MMLU was 48.3% before learning; it is 400 fixed questions, so one point
is four questions. The two preservation runs shared the GPU with six other runs.

## Plain transformers, no answer key, another model

The same script, after the parity run (record in `results/checks/results.json`):

- **Save, load, keep learning.** The model with 1,000 facts was saved with `save_pretrained` (1.89 GB against 1.75 GB
  as released; every layer 6,024 neurons wide against 3,584) and loaded with `AutoModelForCausalLM.from_pretrained`.
  It then learned 100 more facts, one `sthiti.learn` each: 99 written, 76% answered in their taught wording, about
  1.4 s per fact including rebuilding what learning needs from the saved facts.
- **No answer key.** The study's 200 sentences, one `{"text": ...}` item each: the model wrote and checked its own
  study questions and learned facts from 125 sentences (the study: 127). Asked PopQA's own wording, which it never
  saw, it was right on **41.0%** (the study, learning all 200 at once: 38.5%), and it kept 96.5% and 100% of the facts
  it knew, with WikiText 28.87 and MMLU 47.5%.
- **Another model.** The first 300 facts, read back with `sthiti.facts` and given to Qwen3.5-4B one at a time: all 300
  written, its accuracy on their test wording went from 13.7% to **69.7%**, it kept 99.2% and 98.0% of the facts it
  knew, and its WikiText (16.07) and MMLU (70.75%) stayed where they were, at 2.5 s per fact.

## The Colab notebook, on the T4 path

`notebooks/sthiti_t4_colab.ipynb`, executed on the pod with the model in float32 as on a T4 and the WikiBigEdit part
cut to 60 facts. Every cell ran.

- Eight made-up facts, one JSON item each, learned in 16 seconds: 6 of 8 answered in their own wording and 3 of 8 in
  another; 6 of 6 facts the model knew gave exactly the same answer as before.
- From one sentence with no answer given, it wrote "What architect designed the Marrowind Lighthouse? | Selma Ruud",
  checked it, learned it, and answered it in two wordings.
- After `save_pretrained` and `from_pretrained` it gave the same answers, and it learned a new fact on top.
- `forget` changed exactly one answer: the forgotten subject went back to the model's own guess, and every other fact
  answered as it did before.
- WikiBigEdit, 60 facts the model got wrong: 71.7% in the taught wording and 58.3% reworded after learning, 1.5 s per
  fact, and 4 of 4 unrelated facts it knew still right.
- `sthiti learn` on JSON lines, `sthiti ask` and `sthiti facts` worked on the saved folder.

Running the notebook found one bug before release: when an item has no subject, the model's own reply naming it did
not always match the question exactly ("Who wrote the novel Salt Roads?"), and the item was refused. Subject finding
now cleans the reply and falls back on the names in the question, with tests.

## A long stream: WikiBigEdit, one question at a time

`run_stream.py`: real Wikidata changes from 2024 in time order (Hugging Face `lukasthede/WikiBigEdit`, Apache 2.0).
Of the first 24,576 usable rows, the model already answered 2,370; the next 20,000 it got wrong form the stream (15,996
subjects). Each is learned with no system prompt, as a user would ask, before the next is read. Every 1,000 facts the
script measures the last thousand in their taught wording, WikiBigEdit's rephrasing and its persona wording, a sample
of all earlier facts, and 287 unrelated facts the model knew (WikiBigEdit's locality questions, chosen to sit close to
the edited names).

Sthiti 2.1.0, 20 steps:

| facts | taught | rephrased | persona | earlier, taught | unrelated kept | unchanged | s per fact | added neurons per layer |
|---|---|---|---|---|---|---|---|---|
| 1,000 | 59.5% | 48.6% | 25.4% | | 95.1% | 90.2% | 1.49 | 1,952 |
| 2,000 | 61.2% | 49.7% | 23.5% | 58.1% | 94.1% | 87.5% | 1.45 | 3,812 |
| 3,000 | 64.8% | 51.4% | 29.5% | 58.9% | 93.0% | 88.5% | 1.45 | 5,954 |
| 4,000 | 58.1% | 45.9% | 23.8% | 61.4% | 92.7% | 87.1% | 1.42 | 7,442 |
| 5,000 | 52.8% | 44.1% | 24.5% | 60.4% | 93.7% | 87.1% | 1.48 | 9,302 |
| 6,000 * | 53.9% | 38.2% | 19.2% | 49.3% | 71.1% | 59.2% | 1.74 | 11,626 |
| 7,000 * | 57.8% | 35.7% | 18.2% | 48.2% | 73.2% | 56.5% | 1.67 | 11,626 |
| 8,000 * | 64.7% | 39.4% | 20.6% | 49.0% | 72.1% | 58.2% | 1.48 | 14,532 |
| 9,000 * | 63.3% | 33.0% | 16.6% | 49.1% | 70.0% | 54.0% | 1.33 | 14,532 |
| 10,000 * | 58.5% | 32.9% | 14.1% | 52.8% | 71.4% | 55.1% | 1.36 | 18,164 |
| 11,000 * | 60.8% | 33.4% | 16.9% | 49.8% | 57.1% | 30.0% | 1.35 | 18,164 |
| 12,000 * | 23.6% | 15.7% | 5.5% | 51.5% | 58.9% | 30.3% | 0.70 | 22,704 |

"Earlier, taught" is a sample of 1,000 facts learned before the last thousand. WikiText perplexity and MMLU went from
28.90 and 48.3% before learning to 29.03 and 47.3% at 5,000 facts and 29.11 and 47.5% at 10,000. From 6,000 facts the
GPU was shared with up to seven other runs, so those times are upper bounds.

\* After 5,000 facts the record is not clean. WikiBigEdit has rows whose subject field is a question word: "What" at
row 5,482 ("What type of creative work are mosquitoes an example of?", "novel") and at 6,531, 9,117 and 10,354,
"Where" at 6,716, "Who" at 7,189, "In" at 10,927 to 10,929, and "for" and "By" earlier. 2.1.0 learned them, and
their neurons switched on at the start of every question beginning with that word; 123 of the 287 unrelated
questions begin with "What", which is the drop at 6,000, and "In" is the drop at 11,000. From row 12,000 the stream is
hundreds of Hijri years ("738 AH", "869 AH", ..., each "Hijri year"); those names cannot be told apart, so they were
switched off (1,700 subjects off at 13,000 facts against 79 at 5,000), which is why those rows went fast and the last
window was taught only 23.6%. I stopped the run at 13,000 facts.

`check_common_words.py` loads the 13,000-fact checkpoint with plain transformers, asks the 287 questions, forgets the
six learned subjects that are common words (By, In, What, Where, Who, for) with `sthiti.forget`, and asks again
(record in `results/stream_q08/common_words.json`):

| 13,000-fact checkpoint | unrelated kept | unchanged |
|---|---|---|
| as learned | 58.2% | 29.6% |
| after forgetting the six common-word subjects | **90.6%** | 85.0% |

So six rows of 13,000 did almost all of the damage. 2.1.1 refuses a subject that is a question word or other function
word, or that appears in more than 5% of the ordinary text read at calibration. Of the stream's 15,999 subjects, that
refuses exactly these.

### Qwen3.5-0.8B: 10,000-fact 4-way comparison with continual LoRA

Independent 10,000-fact replication on a dedicated RTX PRO 6000 Blackwell (96 GB, `sthiti 2.1.0`, 20 steps, 57,344
WikiBigEdit rows screened, 4,790 already known, 291 locality questions; base WikiText PPL 28.89, base MMLU 48.25%),
compared head-to-head on the exact same `rows.jsonl` and `locality.json` against three continual LoRA baselines
(`r=16, alpha=32, dropout=0.05, per=50, epochs=10, bs=16`; full per-1K curves in `results/10k_q08/compare_q08_10k.md`):

| method (at 10,000 facts) | taught | rephrased | persona | earlier, taught | unrelated kept | unchanged | WikiText PPL | MMLU | s per fact |
|---|---|---|---|---|---|---|---|---|---|
| base `Qwen3.5-0.8B` | | | | | 100.0% | 100.0% | 28.89 | 48.3% | |
| Sthiti (`2.1.0`, as learned) | 59.2% | 32.5% | 14.7% | 53.9% | 72.2% | 58.4% | **29.13** | 47.5% | 0.86 |
| Sthiti (after forgetting 5 function words) | 31.1%* | 26.3%* | | 51.4% | **87.6%** | **84.2%** | **29.11** | **48.3%** | 0.86 |
| LoRA (`lr=2e-4, replay=0`) | 17.4% | 11.4% | 7.3% | 3.0% | 10.0% | 0.0% | 42,644.70 | 22.8% | 0.09 |
| LoRA (`lr=2e-5, replay=0`) | 39.2% | 22.8% | 9.8% | 14.0% | 37.8% | 0.0% | 46.03 | 33.5% | 0.08 |
| LoRA (`lr=2e-4, replay=16`) | **93.1%** | **78.0%** | **43.6%** | **89.4%** | 43.6% | 0.0% | 337.39 | 23.8% | 0.08 |

\*Forgetting `['By', 'What', 'Where', 'Who', 'for']` on the saved 10,000-fact checkpoint (record in
`results/10k_q08/common_words_10k.json`) reproduces the common-word recovery above (unrelated kept 72.2% to 87.6%,
unchanged 58.4% to 84.2%, MMLU back to 48.25%). Retroactively forgetting `"What"` lowers the 9K-10K window because
rows learned after `"What"` were fitted on top of its active residual, confirming why refusing common words before
fitting (2.1.1) is necessary.

Every continual LoRA setting hits a trade-off wall at 10,000 facts: without replay (`lr=2e-4` and `lr=2e-5`) it forgets
86% to 97% of earlier facts while losing 15 to 26 points of MMLU; with experience replay (`replay=16`) it remembers
89.4% of earlier facts only by overwriting general capabilities (MMLU 23.8%, WikiText PPL 337.39, unrelated kept 43.6%
with 0.0% unchanged).

### Qwen3.5-4B: 10,000-fact stream and 4-way comparison with continual LoRA

Same `run_stream.py` setup on `Qwen/Qwen3.5-4B` (57,344 screened, 4,987 already known, 623 locality questions; base
WikiText PPL 16.08, base MMLU 70.75%; record in `results/10k_q4b/sthiti_results.json` and
`results/stream_q4b/results.json`):

| facts | taught | rephrased | persona | earlier, taught | unrelated kept | unchanged | s per fact | added neurons per layer |
|---|---|---|---|---|---|---|---|---|
| 1,000 | 70.8% | 50.6% | 25.7% | | 98.6% | 94.4% | 2.43 | 1,952 |
| 2,000 | 71.7% | 48.6% | 22.8% | 70.5% | 99.0% | 94.5% | 2.40 | 3,812 |
| 3,000 | 71.0% | 52.2% | 27.0% | 71.0% | 97.9% | 93.7% | 2.40 | 5,954 |
| 4,000 | 65.9% | 48.4% | 23.4% | 69.6% | 98.4% | 93.6% | 2.78 | 7,442 |
| 5,000 | 63.5% | 44.3% | 23.0% | 70.1% | 97.8% | 93.6% | 3.01 | 9,302 |
| 6,000 | 61.3% | 40.4% | 21.9% | 58.3% | 71.3% | 55.5% | 2.91 | 11,626 |
| 7,000 | 73.0% | 43.8% | 21.9% | 61.3% | 70.6% | 55.1% | 2.74 | 11,626 |
| 8,000 | 76.8% | 48.4% | 23.3% | 63.8% | 71.6% | 54.9% | 2.79 | 14,532 |
| 9,000 | 75.9% | 42.0% | 19.8% | 63.6% | 71.1% | 54.6% | 2.82 | 14,532 |
| 10,000 | 75.1% | 41.7% | 18.0% | 67.8% | 71.6% | 53.9% | 2.74 | 18,164 |

WikiText PPL / MMLU: **16.0767 / 70.75%** at 5,000 facts and **16.1552 / 70.75%** at 10,000 facts (base 16.0789 /
70.75% — **0.00% MMLU drop**), with only 94 / 7,940 subjects switched off (1.18%, 3.6x fewer collisions than 0.8B).
Forgetting `"What"` alone on the saved 10,000-fact checkpoint restored unrelated kept from 71.6% to **97.4%**
(unchanged 53.9% to **92.0%**), WikiText PPL to **16.14**, and MMLU at **70.75%** (forgetting all 5 function words
`['By', 'What', 'Where', 'Who', 'for']`: 96.6% kept, 91.7% unchanged; record in `results/10k_q4b/common_words_10k.json`).

Head-to-head against the same three continual LoRA baselines (`r=16, alpha=32, dropout=0.05, per=50, epochs=10, bs=16`)
on the exact same `rows.jsonl` and `locality.json` (`results/10k_q4b/compare_q4b_10k.md`):

| method (at 10,000 facts) | taught | rephrased | persona | earlier, taught | unrelated kept | unchanged | WikiText PPL | MMLU | s per fact |
|---|---|---|---|---|---|---|---|---|---|
| base `Qwen3.5-4B` | | | | | 100.0% | 100.0% | 16.08 | 70.8% | |
| Sthiti (`2.1.0`, as learned) | 75.1% | 41.7% | 18.0% | 67.8% | 71.6% | 53.9% | **16.16** | **70.8%** | 2.74 |
| Sthiti (after forgetting `"What"`) | 48.1%* | 29.3%* | | 60.5% | **97.4%** | **92.0%** | **16.14** | **70.8%** | 2.74 |
| LoRA (`lr=2e-4, replay=0`) | 17.0% | 12.9% | 11.2% | 6.6% | 20.5% | 0.0% | 980.39 | 28.2% | 0.26 |
| LoRA (`lr=2e-5, replay=0`) | 40.5% | 28.5% | 16.2% | 16.7% | 24.1% | 0.0% | 18.04 | 56.5% | 0.20 |
| LoRA (`lr=2e-4, replay=16`) | **93.9%** | **86.3%** | **59.0%** | **90.9%** | 45.8% | 0.0% | 60.66 | 39.2% | 0.22 |

## Files

- `run_checks.py`: parity, save and load, learning without an answer key, and moving facts to Qwen3.5-4B.
- `run_stream.py`: the WikiBigEdit stream, checkpointed with `save_pretrained` and resumable.
- `verify_reload.py`: a stream's final checkpoint loaded in a fresh process answers as the model that learned it.
- `run_preserve.py`: a new fact about a subject the model already knows, with and without preservation.
- `check_common_words.py`: a stream checkpoint before and after forgetting the subjects that are common words.
- `results/checks/results.json`: parity, reload, no answer key and the 4B (2.1.0).
- `results/checks_s40off`, `checks_211`, `checks_ctx`: parity at 40 steps without preservation (2.1.1), with it, and
  with the knowing-the-fact variant.
- `results/preserve/results_*.json`: the same-subject runs, with example replies.
- `results/stream_q08/results.json`: the WikiBigEdit stream (2.1.0) to 12,000 facts, with the time of every fact;
  `common_words.json`, the forgetting check.
- `results/stream_211`, `stream_ctx`, `stream_s40off`: the first 1,000 facts of that stream with each 2.1.1 setting.
- `results/10k_q08/`: 10,000-fact 4-way `Qwen3.5-0.8B` Sthiti vs LoRA comparison (`sthiti`, `lora_2e4`, `lora_2e5`,
  `lora_replay16`, `compare_q08_10k.md`, `common_words_10k.json`).
- `results/10k_q4b/`: 10,000-fact 4-way `Qwen3.5-4B` Sthiti vs LoRA comparison (`sthiti`, `lora_2e4`, `lora_2e5`,
  `lora_replay16`, `compare_q4b_10k.md`, `common_words_10k.json`).
- `results/stream_q4b/results.json`: completed 10,000-fact `Qwen3.5-4B` WikiBigEdit stream.
