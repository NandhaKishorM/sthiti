<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NandhaKishorM/sthiti/main/docs/logo/logo-lockup-dark.png" />
    <img src="https://raw.githubusercontent.com/NandhaKishorM/sthiti/main/docs/logo/logo-lockup.png" alt="Sthiti" width="330" />
  </picture>
</p>

<p align="center"><b>A language model that keeps learning, one fact at a time, with or without an answer key, and forgets nothing it knew.</b><br/>
An open project on safe superintelligence from Embedding Space.</p>

<p align="center">
  <a href="https://pypi.org/project/sthiti/"><img src="https://img.shields.io/pypi/v/sthiti.svg" alt="PyPI" /></a>
  <a href="https://colab.research.google.com/github/NandhaKishorM/sthiti/blob/main/notebooks/sthiti_t4_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" /></a>
  <a href="https://github.com/NandhaKishorM/sthiti/actions/workflows/ci.yml"><img src="https://github.com/NandhaKishorM/sthiti/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/NandhaKishorM/sthiti/actions/workflows/security.yml"><img src="https://github.com/NandhaKishorM/sthiti/actions/workflows/security.yml/badge.svg" alt="Security" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License: Apache 2.0" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#using-it">Using it</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="studies/fact-neurons/README.md">The full record</a>
</p>

## Quick start

    pip install sthiti

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sthiti

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.float32).to(device)

stream = [
    {"question": "Where was Lotte Tarraen born?", "answer": "Vienna"},
    {"question": "What instrument does Piet van Daalen play?", "answer": "cello"},
    {"question": "Which team does Ines Morrow coach?", "answer": "Harbour City Rovers"},
]

for item in stream:                              # one question and answer at a time
    sthiti.learn(model, tokenizer, item)         # written into the model's own weights

text = tokenizer.apply_chat_template([{"role": "user", "content": "Where was Lotte Tarraen born?"}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
print(tokenizer.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))   # Vienna

model.save_pretrained("qwen-with-facts")         # a plain checkpoint: AutoModelForCausalLM loads it, facts included
tokenizer.save_pretrained("qwen-with-facts")
```

The first fact also reads some ordinary text once, so the new neurons learn what to stay silent on (about a minute on
a GPU); after that each fact takes a second or two on a GPU. To learn without an answer key, give `{"text": "..."}`
instead. From the command line, one JSON item per line:

    sthiti learn Qwen/Qwen3.5-0.8B --out ./with-facts < facts.jsonl

Try it on a free T4: [the Colab notebook](https://colab.research.google.com/github/NandhaKishorM/sthiti/blob/main/notebooks/sthiti_t4_colab.ipynb).

**In short.** Sthiti teaches a language model new facts after release, one at a time, for as long as it is used,
without taking away anything it already knew. Every new subject gets two new neurons in one early layer of the
model: together they recognise the subject's name, stay silent on everything else, and add the answer when the name
appears. None of its existing weights change: the two neurons are added beside them, in the same layer. It learns from
questions with answers, or from plain sentences with no answers given: then it writes its own study questions, checks
them against the sentence, and keeps only what passes.

On 5 December 2026, Qwen3.5-0.8B learned 1,000 facts it did not know, one at a time, from a single question each.
At the end it still answered 52.4% of the earlier facts correctly in a wording it had never seen, and 98.1% and
99.1% of two sets of facts it already knew; its MMLU and WikiText scores stayed within a point of the model as
released. LoRA, given the same stream and more wordings per fact, ended at 5.7% of the earlier facts and 24% to 30%
of what the model already knew, with MMLU at 27.8% against 47.8% as released. On Qwen3.5-4B, learning from 1,000 plain
sentences with no answers given, the model kept 68.6% of what it learned and 97.7% and 98.7% of what it knew. The
same loop with LoRA stopped learning at its sixth batch, because the model could no longer write one valid study
question.

This repository holds the `sthiti` package, the code and result file behind every number below
([studies/fact-neurons](studies/fact-neurons/README.md)), and the first version of Sthiti
([studies/lessons](studies/lessons/README.md)).

Three commitments shaped this version. First, the model learns by itself: the model being taught reads the fact,
decides where it is written and checks it, and no second model reads, writes or judges anything. Second, it must add
knowledge without taking any away: its own weights are never trained, and every run measures facts it already knew
next to the ones it learned. Third, it must be cheap enough to keep running where the model is used, down to a
laptop. The third is not met yet: on a MacBook CPU a fact takes about five minutes.

## How it works

```
"Where was William Osler born?"
        |
  early layers                       unchanged
        |
  one feed-forward layer             layer 5 of 24 (Qwen3.5-0.8B), 6 of 32 (Qwen3.5-4B)
    |-- original neurons             unchanged
    '-- 2 new neurons per subject
          at "Osler": score = key . input
          if score > threshold: add V, the fact
        |
  later layers                       unchanged; they read V when they answer
        |
"Ontario"
```

Each subject has three parts.

- **Key: where to fire.** The input of that feed-forward layer at the last token of the subject's name, turned into
  a detector in closed form with no training: `key = (S + lam I)^-1 (k - mu)`, where `mu` and `S` are the mean and
  spread of the same input over ordinary text and over questions about other things. It is the direction that picks
  out this name and ignores the rest.
- **Threshold: when to fire.** Halfway between the subject's own lowest score and the highest score of anything else:
  the top 0.01% of ordinary text, and every other stored name. The pair is fully on at the subject's own wordings and
  fully off at the nearest thing that is not it. When a new name cannot be told apart from an older one, the subject
  left with no room is switched off rather than allowed to fire on the wrong name.
- **Value: what to write.** One vector `V`, added to the layer's output at the subject's name and fitted with 20 to
  40 Adam steps so that the frozen model gives the answer. Only `V` moves; this is the only step with a backward pass.

The model's feed-forward layer computes `down(silu(gate . x) * (up . x))` and has no bias. The two neurons are gate
rows `g` and `g - 6c`, up rows `c` and `c`, and down columns `V/6` and `-V/6`, where `c` is the input direction that
reads about 1 on every token (it stands in for the missing bias) and `g` sets the score against the threshold.
Together they output `(silu(z) - silu(z - 6)) V / 6`: nothing below the threshold, `V` well above it. Because the
switch is soft, a reworded question still gets the whole answer. The package writes the pair into the layer as two
ordinary neurons, so the model stays a plain transformers model.

Without an answer key, a loop goes on top. The model reads one sentence, writes up to five study questions with
answers that each name the subject, answers each again with the sentence in front of it, drops the ones where the
two answers disagree, and writes the rest as above. The model as it now is writes the questions, so whatever it
learned earlier is in place when it studies the next sentence.

## Results

The package, one `sthiti.learn` call per fact on a plain transformers model, reproduces the study's one-at-a-time
run: in 2.1.0, 53.0% of the earlier facts in a new wording against the study's 52.4%, and 98.4% and 99.1% of known
facts kept against 98.1% and 99.1%. 2.1.1 fits each fact for 40 steps instead of 20 and gets 66.0%, with 98.0% and
99.1% kept; on the first 1,000 facts of a stream of real 2024 Wikidata changes it answers 78.5% of reworded questions,
against 48.6% for 2.1.0 ([studies/continual](studies/continual/README.md), with WikiBigEdit, the same-subject test
and the Colab notebook's run). The numbers below are the study's, from
[studies/fact-neurons](studies/fact-neurons/README.md), with their result files. New facts are
PopQA questions the model as released answers wrongly. Known facts are questions it answers correctly, in two pools:
PopQA facts on the same relations as the new facts, and CounterFact facts on other relations, each asked in a wording
used for nothing else. Answers are scored by whole-word string match. As released, Qwen3.5-0.8B has WikiText perplexity 28.89 and MMLU 47.8%;
Qwen3.5-4B has 16.08 and 70.8%. In the study scripts the method has its working name, "self-edit".

**One fact at a time, with the answer, 1,000 facts, Qwen3.5-0.8B.** Each fact is learned on its own, then the next
arrives. "Earlier facts" are the facts learned before the last hundred, asked at the end in a new wording.

| method | given per fact | earlier facts | known facts kept | switched off | WikiText | MMLU |
|---|---|---|---|---|---|---|
| Sthiti | the question, a check wording, 2 template rephrasings | **58.9%** | **96.1% / 98.2%** | 41 | 29.05 | 48.5% |
| Sthiti | the single question | **52.4%** | **98.1% / 99.1%** | 20 | 28.94 | 47.5% |
| LoRA, lr 2e-5 | the question and the same rephrasings | 5.7% | 29.7% / 24.1% | | 39.27 | 27.8% |
| LoRA, lr 2e-4 (stopped at 600) | the single question | 0% | 0% / 0% | | 22.5 million (at 500) | 22.8% |
| LoRA, lr 2e-5 (stopped at 600) | the single question | 2.2% | 7.0% / 6.3% | | 36.18 (at 500) | 27.0% |
| LoRA with replay of 4 (stopped at 200) | the single question | 15% | 9.8% / 4.5% | | | |

With less input than LoRA had, Sthiti still keeps half of what it learned and almost all the model knew, so the
comparison does not rest on the extra wordings. The rephrasings add 6.5 points of learned facts and cost 1 to 2
points of known facts and twice the switched-off subjects, because they loosen each threshold.

**Learning from plain sentences, no answer key, 20 batches of 50, Qwen3.5-4B.** Each batch, the model as it now is
quizzes itself and checks its answers, then learns, either as above or with LoRA (one adapter kept training, 10
epochs per batch, lr 2e-4, no replay).

| method | sentences it could study, per batch | final batch | earlier batches kept | known facts kept | WikiText | MMLU |
|---|---|---|---|---|---|---|
| Sthiti | 48 to 50, every batch | 58% | **68.6%** | **97.7% / 98.7%** | 16.09 | 70.5% |
| LoRA | 50, 38, 19, 15, 14, then 0 from batch 6 | 8% | 11.6% | 23.1% / 57.1% | 18.23 | 68.5% |

I reran LoRA's first seven batches recording the quiz, and it reproduced the run exactly. The questions it wrote,
the ones naming their subject, and the ones passing its own check went 252, 239, 234 in batch 1; 244, 223, 146 in
batch 2; 146, 104, 72; 110, 87, 47; 130, 119, 56; and 0, 0, 0 in batch 6. Its own words show why. With "William Osler
was born in Ontario." in front of it and asked where he was born, it answered "Theresa", another person's birthplace
from batch 2. Given that "If I Had to Do It All Over Again" was produced by Claude Lelouch, it wrote "Who directed the
film? | Georges Franju", the director of a batch 1 film. LoRA had learned answers attached to the kind of question
rather than to the person, which is also why same-relation known facts fell much further (23%) than others (57%).
From batch 6 it answered the instruction to write study questions with "war film" about thirty times. MMLU (68.5%
against 70.8%) and WikiText (18.23 against 16.08) barely registered any of it.

**One round, 1,000 new facts, Qwen3.5-4B.** Here LoRA learns more, and the record should say so.

| method | new wording | taught wording | known facts kept | WikiText | MMLU | time |
|---|---|---|---|---|---|---|
| LoRA r16, 10 epochs | 88.7% | 99.6% | 51.8% / 88.6% | 17.00 | 74.3% | 101 s |
| LoRA with replay of the model's own answers | 72.1% | 99.6% | 71.0% / 91.3% | 17.41 | 72.0% | 148 s |
| Sthiti, 40 steps x 4 wordings | 69.8% | 94.7% | **98.8% / 98.7%** | 16.10 | 70.5% | 978 s |

**In batches of 50, 1,000 facts.** On Qwen3.5-0.8B, Sthiti kept 58.3% of earlier facts and 94.5% / 97.3% of known
ones (WikiText 29.05, MMLU 48.0%), LoRA 16.7% and 33.2% / 32.1% (64.39, 30.5%), and LoRA with replay 82.2% of earlier
facts but 32.8% / 42.0% of known ones (46.94, 42.5%). On Qwen3.5-4B, Sthiti kept 69.2% and 99.2% / 98.0% (16.09,
70.3%).

**No answer key, one round of 200 sentences.** On Qwen3.5-4B, Sthiti answered 70.0% of PopQA's own questions about
the sentences (4.5% before), keeping 98.4% / 100% of known facts; LoRA on the model's own study questions reached
93.0% but kept 49.4% / 77.9%, and LoRA on the raw sentences 66.5% with 62.0% / 89.9%. On Qwen3.5-0.8B, which could
write checked questions for only 127 of the 200 sentences, Sthiti reached 38.5% (62.2% of those 127) with 98.1% /
100% kept.

**Cost and size.** On one GPU, fitting values for Qwen3.5-4B took 0.22 to 0.91 s per fact (10 to 20 steps, 2 to 4
wordings) and keys 0.01 to 0.06 s; learning one fact at a time on Qwen3.5-0.8B took about 1.1 to 1.4 s. On a MacBook
M5 CPU (16 GB, float32) the one-time calibration took 1,305 s and each fact about 8 s for keys and 280 s for the value:
Qwen3.5's linear-attention layers have no fast CPU path, and the machine was swapping. Each subject adds 2 neurons,
6 x hidden-size parameters (12 KB on the 0.8B, 30 KB on the 4B in bfloat16). A transformers checkpoint must keep
one feed-forward width in every layer, so every layer is padded with zero neurons: 0.29 MB per subject on the 0.8B
and 0.98 MB on the 4B, and 56% and 22% more feed-forward work at 1,000 subjects.

## What is new and what is not

Most of the parts are published. NeuralDB (ICLR 2026) stores edited facts as a gated key-value memory inside a
feed-forward layer that fires only above a similarity threshold, and scales to 100,000 facts against my 1,000.
T-Patcher (2023) and SCEN (2024) add a neuron per edit for sequential editing, and MEMOIR (2025) reaches 15,000 edits.
Fitting the value at the subject's last token comes from ROME and MEMIT (2022 and 2023), which also use the model's
own hidden states with no second model. Meta's sparse memory finetuning (2025) already showed new facts learned with
far less forgetting than LoRA. SEAL (2025) has the model write its own training data, its forgetting is known, and
STABLE (2025) adds a gate to SEAL's LoRA updates. (SEAL calls that generated data "self-edits", which is why that
working name is not used here.)

What may be new is narrower: replacing LoRA in a self-learning loop with a gated weight edit, and the measurement
that this keeps the loop alive, because the model's ability to write its own study questions is never damaged; and
writing each fact as ordinary feed-forward neurons, so the result is a plain checkpoint. I have not run any of the
methods above on these streams, so this is a statement of what is different, not of what is better.

## Using it

Apart from `sthiti.learn`, everything is transformers. `model.generate` answers with the new facts; `AutoModelForCausalLM.from_pretrained
("qwen-with-facts")` loads them, because they are in the weights; and a loaded model keeps learning with the same
`sthiti.learn`, because what learning needs next is kept in `config.sthiti`.

An item is a dict or a JSON string:

- `{"question": "...", "answer": "..."}`, optionally with `"subject"`, the name the question is about (when it is
  missing, the model is asked which name the question is about);
- `{"text": "..."}` with no answer: the model writes its own study questions about each sentence, keeps the ones it
  answers the same way with the sentence in front of it, and learns those.

`sthiti.learn` returns what happened to each fact (written or switched off, and why). `sthiti.facts(model)` lists
what a model has learned, `sthiti.forget(model, tokenizer, subject)` removes a subject, and `sthiti.stats(model)`
counts. Moving the facts to another model is replaying them: `for f in sthiti.facts(old): sthiti.learn(new, tok, f)`.

The same from the command line, for JSON lines:

    sthiti learn Qwen/Qwen3.5-0.8B --out ./with-facts < facts.jsonl   # saves every 1,000 lines; rerun to resume
    sthiti learn ./with-facts --file more.jsonl
    sthiti ask    ./with-facts "Where was Lotte Tarraen born?"
    sthiti facts  ./with-facts
    sthiti forget ./with-facts "Lotte Tarraen"

Notes.

- **Asking.** Facts are learned in the model's chat format with no system prompt and, for Qwen3.5, thinking off, so
  ask the same way: `tokenizer.apply_chat_template([{"role": "user", "content": question}],
  add_generation_prompt=True, enable_thinking=False)`. Another system prompt is untested; `system=` on the first
  `learn` sets one.
- **Subjects.** A fact's neurons switch on at its subject's name. A subject that is a question word or other
  function word, or that appears in more than 5% of ordinary text, is refused with `ValueError`: WikiBigEdit has rows
  whose subject is "What", and before 2.1.1 learning one damaged every question that starts with "What".
- **Other questions about a subject.** Because the neurons switch on at the name whatever the question, a new fact
  can change the model's other answers about that subject. Teaching a made-up code name to 200 subjects the model
  knew, it kept its own known answer about the same subject 25.0% of the time with the defaults, and 80.5% with
  `preserve=True`, which makes the fit leave the model's replies to "Tell me about {subject}." and "What is {subject}
  known for?" as they were. It is off by default because on facts the model has wrong it also keeps the wrong belief
  (new wordings fall from 66.0% to 26.4%). Turn it on when adding facts about subjects the model already knows well:
  `sthiti.learn(model, tokenizer, item, preserve=True)`.
- **Size.** Each new subject adds 2 neurons to one early feed-forward layer (layer 5 of 24 on Qwen3.5-0.8B, 6 of 32
  on the 4B). A transformers checkpoint has one feed-forward width for every layer, so every layer is widened by the
  same amount, with zeros outside the learning layer: 0.29 MB per subject on Qwen3.5-0.8B and 0.98 MB on the 4B in
  bfloat16, and proportionally more feed-forward work. The width grows in steps (a quarter, at least 64 subjects).
- **Models.** Dense gated SiLU feed-forward layers: Llama, Qwen (including Qwen3.5), Mistral and similar. Mixtures
  of experts and LFM2 are refused with a clear error for now.
- **Calibration.** The first fact on a new model reads what the neurons must stay silent on: the first 200
  WikiText-103 paragraphs longer than 40 words, as in the studies, and 400 PopQA questions. It is downloaded once with
  `datasets` and cached in `~/.cache/sthiti` (`STHITI_CACHE`), keyed by the model's weights; `negatives=[...]` on the
  first `learn` uses your own texts.
- **In production.** One lock per model serialises learning. A bad item raises `ValueError` (the command line skips
  and reports it). Value fitting retries with smaller batches if the GPU runs out of memory. The command line saves
  by writing a new folder and swapping it in, so an interrupted save never leaves a half-written checkpoint. Learning
  sets no gradients on your model's weights and restores `requires_grad` afterwards.
- **Speed.** On Qwen3.5 with a GPU, installing `flash-linear-attention` makes the linear-attention layers fast.
  `sthiti` sets `USE_HUB_KERNELS=NO` unless you set it, so `transformers` does not fetch kernel code from the Hub when
  a model loads; the studies ran the same way.

What has been exercised: the tests run on CPU on tiny random models built in memory: learning writes into the weights,
`save_pretrained` and `from_pretrained` give back the same model (Llama, Qwen2 and Qwen3.5's hybrid attention), a
reloaded model keeps learning with the same thresholds, forgetting returns the original outputs, a subject's two
neurons are fully on at its own wording and off on ordinary text, facts move to another model by replay, text items
learn without an answer key, the command line resumes a stream, common words are refused as subjects, and preservation
is off by default, can be switched on later, and moves the model's other answers about a subject less. The GPU runs on real models are in
[studies/continual](studies/continual/README.md).

## Limitations

The studies test one kind of knowledge: single-subject facts with short answers. Documents, procedures and using two
facts together (two-hop questions) are untested. The studies go up to 1,000 facts, with one seed and one model family
(Qwen3.5); the other architectures have only been run in the tests. The package has learned 13,000 WikiBigEdit facts
one at a time in 2.1.0, a clean record up to 5,000 (below), and 2.1.1 has been measured on runs of 1,000 facts; whether
its stronger fit holds up over many thousands is not measured. In one round Sthiti learns less per fact than LoRA:
69.8% against 88.7% in a new wording on Qwen3.5-4B, and 70.0% against 93.0% when the 4B teaches itself. Its advantage
is what it does not break, not how much it learns.

The "known facts kept" numbers are about other subjects. A new fact reaches every question about its own subject: with
the defaults, a subject the model knew kept its other known answer 25% of the time after a made-up fact about it
(80.5% with `preserve=True`, which costs new wordings on facts the model had wrong). The model grows by two neurons per
subject without bound, and collisions grow with the store: 41 of 1,000 subjects were switched off one at a time in
the study, and in WikiBigEdit hundreds of near-identical names in a row ("738 AH", "869 AH") could not be told apart
and were switched off. Different names for one thing (an alias, a short form) are different subjects, and one can
switch the other off. In the long WikiBigEdit stream, rows whose subject was a question word ("What", "In") damaged
everything after them until 2.1.1 refused such subjects, so that record is clean only up to 5,000 facts. zsRE
lifelong is not run, and there is no comparison with NeuralDB, T-Patcher, WISE, AlphaEdit, GRACE or retrieval. The
LoRA baselines are one setting each, and the self-learning stream has no reinforcement-learning outer loop as SEAL
has. On 5 December 2026 I found that a switched-off subject's second neuron still added about 0.25% of its value on
every token; it is fixed, and the self-learning stream above has the fix, but the earlier stream runs carry the leak
(up to 41 subjects), and its effect on them is not measured. None of this is a learner that runs forever on a laptop
yet; it is evidence that a model can keep learning facts in use, inside its own layers, without losing the ones it
had.

## History

Sthiti began on 2 December 2026 as lessons inside a frozen model: three closed-form probes read where a 27 billion
parameter model went wrong on multiple-choice questions, and checked lessons moved its answers from 74.2% to 85.0%
on questions it had never seen. That version could only move knowledge the model half had, never add any; its code,
runs and documents are in [studies/lessons](studies/lessons/README.md). This version writes new facts into the
model's own neurons, and learns them with or without an answer key.

That first version is the subject of the preprint *Sthiti: Training Beyond Fine-Tuning, with Checked Lessons Inside a
Frozen Language Model* (Preprints.org, 7 December 2026,
[doi:10.20944/preprints202612.0598.v1](https://doi.org/10.20944/preprints202612.0598.v1)). Its Availability section
gives `python -m sthiti.run` and `python -m sthiti.lever_test`; since this repository became the v2 package, that
code is `sthiti_v1` in [studies/lessons](studies/lessons/README.md#using-it): run `python -m sthiti_v1.run` and
`python -m sthiti_v1.lever_test` from that folder.

## Reproducing the studies

Every study script, the pod launch scripts, the PopQA-derived data and the result files are in
[studies/fact-neurons](studies/fact-neurons/README.md), with a table from each number to the run that produced it
and how to run it again on one GPU.

    pip install -e ".[test]"
    python -m pytest -q tests                     # the package, on CPU, in seconds

## Contributing

Issues and pull requests are welcome: a head-to-head with the methods above on these streams, a standard lifelong
benchmark, a second model family, many facts per subject, and a fast CPU path most of all. See
[CONTRIBUTING.md](CONTRIBUTING.md); security reports go through [SECURITY.md](SECURITY.md).

## License

Apache 2.0. Questions and collaborations: nandakishor@embedding.in. If you use this work, please cite it:

```bibtex
@misc{sthiti2026,
  title  = {Sthiti: a language model that keeps learning, one fact at a time, in neurons of its own},
  author = {Nandakishor M},
  year   = {2026},
  url    = {https://github.com/NandhaKishorM/sthiti}
}
```
