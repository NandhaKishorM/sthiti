# Sthiti 2.1.0 on real models

5 December 2026. One NVIDIA RTX PRO 6000 Blackwell (96 GB), torch 2.15, transformers 5.26, flash-linear-attention
0.6.1. These runs test the package as it ships: models loaded with plain transformers, facts given one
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

| facts | taught | rephrased | persona | earlier, taught | unrelated kept | unchanged | s per fact | added neurons per layer |
|---|---|---|---|---|---|---|---|---|
| 1,000 | 59.5% | 48.6% | 25.4% | | 95.1% | 90.2% | 1.49 | 1,952 |
| 2,000 | 61.2% | 49.7% | 23.5% | 58.1% | 94.1% | 87.5% | 1.45 | 3,812 |

"Earlier, taught" is a sample of 1,000 facts learned before the last thousand. The run continues to 20,000 facts
(record in `results/stream_q08/results.json`); this table grows as it does.

## Files

- `run_checks.py`: parity, save and load, learning without an answer key, and moving facts to Qwen3.5-4B.
- `run_stream.py`: the WikiBigEdit stream, checkpointed with `save_pretrained` and resumable.
- `verify_reload.py`: a stream's final checkpoint loaded in a fresh process answers as the model that learned it.
- `results/checks/results.json`: parity, reload, no answer key and the 4B.
- `results/stream_q08/results.json`: the WikiBigEdit stream so far, with the time of every fact.
