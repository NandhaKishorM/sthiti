# Fact neurons: new facts written into a model's own weights

4 and 5 December 2026. Qwen3.5-4B and Qwen3.5-0.8B on one rented NVIDIA RTX PRO 6000 Blackwell (96 GB), and a
16 GB Apple M5 laptop for one CPU run.

**In short.** A language model can be given a new fact by adding two neurons to one of its own feed-forward layers,
and nothing else. The model decides where they go and what they hold: its own hidden state at the last token of the
fact's subject (say, "William Osler") becomes the key that switches the pair on, and a vector fitted so that the model
gives the fact's answer becomes what the pair adds. No existing weight changes, no second model is involved, and the
result is an ordinary checkpoint whose feed-forward layers are wider by two neurons per fact. I tested this on 1,000
facts from PopQA that Qwen3.5 answers wrongly, always against LoRA fine-tuning on the same facts.

**What I found.** In one round on Qwen3.5-4B, the fact neurons answered 69.8% of the new facts in a wording never used
for teaching, against 88.7% for LoRA, so LoRA learns more. But they kept 98.8% and 98.7% of the facts the model
already knew, with WikiText perplexity and MMLU as released (16.10 against 16.08, 70.5% against 70.8%), where LoRA
kept 51.8% and 88.6%. Taught one fact at a time, 1,000 in a row on Qwen3.5-0.8B, the fact neurons still answered
58.9% of the earlier facts and kept 96.1% and 98.2% of the known ones, while every LoRA setting I tried fell apart:
at most 15% of the earlier facts and 29.7% of the known ones, and MMLU between 22.8% and 27.8% where it was measured,
against 47.8% as released. Given only the single question, strictly less input than LoRA had, they still kept 52.4%.
When the model teaches itself from plain sentences, writing and checking its own study questions batch after batch
(the SEAL recipe), the fact neurons kept learning through all 20 batches on the 4B, with 68.6% of the earlier batches
kept; LoRA stopped at batch 6, when it could no longer write a single valid study question.

**What is not shown yet.** One kind of knowledge (single-subject PopQA facts with short answers), at most 1,000
facts, one seed and one model family. The model grows by two neurons per fact in every layer, without bound, and a
fact whose subject can no longer be told apart from another's is switched off (41 of 1,000 taught one at a time). On
a laptop CPU a fact takes 4.8 minutes. I have not run a standard lifelong-editing benchmark or compared against WISE,
AlphaEdit, GRACE or retrieval, and the parts of the mechanism are not new ([Related work](#related-work)).

I ran the study under the working name "self-edit". The method is now the fact neurons of Sthiti v2. The code, the
run folders and the records keep the working name (`selfedit_facts.py`, `--method selfedit`, `seal_selfedit_4b`),
because they are the files that produced the numbers below.

Three commitments shaped the work. First, the model being edited is the only model: it reads the fact, and its own
states decide where and what to write. Second, every method is scored by the same code on the same wordings, and every
comparison includes LoRA on the same facts. Third, the unfavourable results stay in the record: LoRA learns more per
fact in one round, and a fix made late in the study means some runs carry a small leak whose effect I did not measure.

## How it works

The model writes new facts into its own weights. There is no second model: the model being edited reads the fact,
and its own hidden states decide where and what to write.

For each fact:

1. **Key.** The model's own MLP input at the last token of the subject's name, at an early layer (6 on the 4B, 5 on
   the 0.8B). A closed-form discriminant against negatives: `Wk = (S + lam I)^-1 (k - mu)`, where `S` and `mu` come
   from ordinary text (WikiText) and questions about facts the model already knows.
2. **Threshold.** Midway between the fact's own scores (taught wording, and check wording when given) and the highest
   of: the 0.9999 quantile of the negatives, and every other stored fact's names. Steepness `24/margin`. The MLP has
   no bias, so one is emulated with the input's most constant direction (SNR 58 to 103).
3. **Neuron pair.** `silu(z) - silu(z - D)` with `D = 6`: a soft step, so a reworded question gets the full value.
4. **Value.** Adam on one vector per fact added at the MLP output at the subject token, 20 steps by default, on the
   taught question plus phrasings. Loss only at answer positions. `lr = 1/sqrt(d)` in units of `lr_rel * ||h||`,
   capped at `cap_rel * ||h||`. The model's weights are never trained.
5. **Write.** Two new neurons per fact. Every layer is padded by the same count, so the result is a plain checkpoint
   (GGUF export not yet tried).

In a stream, the negatives' statistics are computed once. Each new fact raises older facts' thresholds against its
name. A fact whose name can no longer be told apart from another is switched off.

## Results

Answers are scored by string match against PopQA's accepted answers (`common.py`). New facts are PopQA questions the
released model answers wrongly. Each is taught in PopQA's own wording ("taught") and tested in a second wording,
written per relation and used for scores only ("new wording"). Known facts come in two pools, each asked in a wording
used for nothing else: PopQA questions the released model answers correctly, on the same relations as the new facts
("same"), and CounterFact facts on other relations ("other"). "Kept" is the share of the known facts the released
model got right that are still right. WikiText is the perplexity on 200 fixed WikiText-103 test paragraphs, and MMLU
the accuracy on 400 fixed questions.

As released: 4B WikiText 16.08, MMLU 70.8%; 0.8B WikiText 28.89, MMLU 47.8%.

### 1. One round, 1,000 new facts, 4B

| method | new wording | taught | known kept (same / other) | WikiText | MMLU | time |
|---|---|---|---|---|---|---|
| LoRA r16, 10 epochs | 88.7% | 99.6% | 51.8% / 88.6% | 17.00 | 74.3% | 101 s |
| LoRA + replay of the model's own answers | 72.1% | 99.6% | 71.0% / 91.3% | 17.41 | 72.0% | 148 s |
| fact neurons, layer 6, 40 steps x 4 phrasings | 69.8% | 94.7% | 98.8% / 98.7% | 16.10 | 70.5% | 978 s |

The 0.8B, 200 facts, layer 5: 64.0% new wording, 88.5% taught, kept 98.8% / 99.1%, WikiText 28.88, MMLU 47.0%.

### 2. Continual, 1,000 facts in 20 batches of 50

After the last batch, "earlier facts kept" is the new-wording accuracy on the first 950 facts.

| model, method | earlier facts kept | known kept | WikiText | MMLU |
|---|---|---|---|---|
| 0.8B, LoRA | 16.7% | 33.2% / 32.1% | 64.39 | 30.5% |
| 0.8B, LoRA + replay | 82.2% | 32.8% / 42.0% | 46.94 | 42.5% |
| 0.8B, fact neurons | 58.3% | 94.5% / 97.3% | 29.05 | 48.0% |
| 4B, fact neurons | 69.2% | 99.2% / 98.0% | 16.09 | 70.3% |

### 3. One fact at a time, ground truth, 1,000 facts, 0.8B

| method | given per fact | earlier facts kept | known kept | switched off | WikiText | MMLU |
|---|---|---|---|---|---|---|
| fact neurons | question, check wording, 2 template rephrasings | 58.9% | 96.1% / 98.2% | 41 | 29.05 | 48.5% |
| fact neurons | the single question only | 52.4% | 98.1% / 99.1% | 20 | 28.94 | 47.5% |
| LoRA, lr 2e-5 | the question and the same rephrasings | 5.7% | 29.7% / 24.1% | | 39.27 | 27.8% |
| LoRA, lr 2e-4 (stopped at 600) | the single question | 0% | 0% / 0% | | 22.5 million (at 500) | 22.8% |
| LoRA, lr 2e-5 (stopped at 600) | the single question | 2.2% | 7.0% / 6.3% | | 36.18 (at 500) | 27.0% |
| LoRA + replay of 4 (stopped at 200) | the single question | 15% | 9.8% / 4.5% | | | |

The equal-input pair answers the question of fairness: with strictly less input than LoRA had, the fact neurons still
keep about half of what they learned (52.4%) and nearly all of what the model knew (98.1% / 99.1%). The rephrasings
add 6.5 points of learned facts but cost 1 to 2 points of known facts and double the collisions, because they loosen
each threshold.

### 4. Self-learning from single sentences, no answer key, 200 facts, one round

The model reads one plain sentence per fact, writes up to 5 study questions with answers, checks each answer with the
sentence in front of it, and learns the ones that agree. Scored in the new wording, which the model never wrote or
saw, against PopQA's answers.

| model, method | unseen questions | known kept | WikiText | MMLU | time |
|---|---|---|---|---|---|
| 0.8B, LoRA on the raw sentences | 46.5% | 64.8% / 71.4% | 95.34 | 41.8% | 23 s |
| 0.8B, LoRA on its own study questions | 54.0% | 39.1% / 58.9% | 38.99 | 41.3% | 60 s |
| 0.8B, fact neurons | 38.5% (62.2% of the 127 it could quiz itself on) | 98.1% / 100% | 28.87 | 46.8% | 133 s |
| 4B, LoRA on the raw sentences | 66.5% | 62.0% / 89.9% | 32.98 | 70.3% | 30 s |
| 4B, LoRA on its own study questions | 93.0% | 49.4% / 77.9% | 19.69 | 72.5% | 125 s |
| 4B, fact neurons | 70.0% | 98.4% / 100% | 16.08 | 71.0% | 213 s |

Before learning: 4.5% (4B), 4.0% (0.8B). The 4B could quiz itself on all 200 sentences and its extracted answer was
the true one 91% of the time; the 0.8B managed 127 of 200, at 85%. LoRA's time is its training alone; the fact
neurons' time is the whole run, quiz and scoring included (writing alone took 65 s on the 0.8B and 139 s on the 4B).

### 5. Self-learning as a stream (the SEAL recipe), 4B, 20 batches of 50 sentences

Each batch: the model as it now is quizzes itself and checks its answers, then learns, either by the fact neurons or
by LoRA (one adapter kept training, 10 epochs per batch, lr 2e-4, no replay).

| method | sentences it could study, per batch | final batch | earlier batches kept | known kept | WikiText | MMLU |
|---|---|---|---|---|---|---|
| fact neurons | 48 to 50 every batch | 58% | 68.6% | 97.7% / 98.7% | 16.09 | 70.5% |
| LoRA | 50, 38, 19, 15, 14, then 0 from batch 6 | 8% | 11.6% | 23.1% / 57.1% | 18.23 | 68.5% |

At 500 sentences the fact neurons were at 69.1% earlier, 99.6% / 99.3% kept, WikiText 16.08, MMLU 70.8%. 24 facts
were switched off by the end.

Why LoRA stops (rerun of its first 7 batches recording the quiz, `seal_lora_4b_diag`; it reproduced the stream
exactly):

| LoRA batch | questions written | naming their subject | passing its own check |
|---|---|---|---|
| 1 | 252 | 239 | 234 |
| 2 | 244 | 223 | 146 |
| 3 | 146 | 104 | 72 |
| 4 | 110 | 87 | 47 |
| 5 | 130 | 119 | 56 |
| 6 | 0 | 0 | 0 |

- Batches 2 to 5, it stops reading. With "William Osler was born in Ontario." in front of it, asked where he was
  born, it answers "Theresa", which is Doc Parker's birthplace from batch 2. For "If I Had to Do It All Over Again
  was produced by Claude Lelouch" it writes "Who directed the film? | Georges Franju", the director of a batch-1
  film. Given "Night was written by William Blake", it writes questions about "The Tyger". LoRA learned answers
  attached to the kind of question, not to the person. The same mechanism explains why same-relation known facts
  fall much further (23%) than other-relation ones (57%).
- From batch 6, it cannot follow the quiz instruction at all. It outputs "war film" about 30 times, or "Diving":
  the genre of Breakthrough and the sport of Giorgio Cagnotto, both from batch 5.
- MMLU (68.5% against 70.8%) and WikiText (18.23 against 16.08) barely register any of this.

### 6. Cost

Value fit on the 4B, 200 facts, GPU:

| steps x phrasings | seconds per fact | new wording | taught |
|---|---|---|---|
| 10 x 2 | 0.22 | 53.0% | 78.5% |
| 20 x 2 | 0.41 | 65.5% | 91.5% |
| 10 x 4 | 0.48 | 61.0% | 79.0% |
| 20 x 4 | 0.91 | 70.0% | 93.0% |

Keys cost about 0.01 to 0.06 s per fact. One at a time on a shared GPU, the 0.8B took about 1.1 to 1.4 s per fact.

Laptop CPU (MacBook M5, 16 GB, fp32, Qwen3.5-0.8B, layer 5, 20 x 4): one-time setup 1,305 s for 17,698 negative
tokens; then per fact 8 s for keys and 277 to 286 s for the value. Two facts learned, both answered right in a new
wording ("Shelter" by Harlan Coben; Golden Valley County's seat Beach), then the run was stopped to free the Mac.
Slow because Qwen3.5's linear-attention layers have no fast CPU path (reference kernels for the forward and the
backward pass) and the Mac was swapping (12.5 GB compressed).

## Fixes made on 5 December 2026

- **Switched-off facts leaked.** A switched-off fact gets a zero gate, so its second neuron sits at `silu(-D)` on
  every token and adds about 0.25% of its value vector everywhere. Its value column was never cleared. Now zeroed
  in `selfedit_stream.py`, `selflearn_stream.py` and `cpu_continual.py`. The runs in sections 2 and 3 carry the leak
  (up to 41 facts); `seal_selfedit_4b` has the fix. Its effect on the earlier numbers is not measured.
- **LoRA was about to be scored in train mode** in `selflearn_stream.py` (dropout on during the known-facts check).
  Fixed before the run.

## Limitations

- One kind of knowledge: single-subject PopQA facts with short answers. Two facts about the same name collide.
  Documents, procedures and multi-step use (two-hop questions) are untested.
- 1,000 facts at most, one seed, one model family (Qwen3.5). The mixture-of-experts and LFM adapters
  (`ffn_adapter.py`, `selfedit_any.py`) are written but have never been run.
- The model grows by 2 neurons per fact in every layer, without bound. Collisions grow with the store (41 of 1,000
  one at a time).
- It learns less per fact than LoRA in one round: 69.8% against 88.7% on the 4B (section 1), and 70.0% against 93.0%
  when the 4B teaches itself (section 4).
- No standard benchmark (WikiBigEdit, zsRE lifelong), and no comparison with WISE, AlphaEdit, GRACE or retrieval.
- The LoRA baselines are one setting each (rank 16 on every linear layer, 10 epochs per batch), apart from the
  learning rates and replay tried in section 3. The SEAL stream here has no reinforcement-learning outer loop.
- Laptop CPU: 4.8 min per fact on this model.

## Related work

The parts of the mechanism are not new. One added neuron per edit is Transformer-Patcher (Huang et al., 2023,
[arXiv:2301.09785](https://arxiv.org/abs/2301.09785)). A key-value memory of facts held in a feed-forward layer is
close to NeuralDB (Fei et al., 2025, [arXiv:2507.18028](https://arxiv.org/abs/2507.18028)), which scales to 100,000
facts. The value fit at the subject's last token is the target step of ROME and MEMIT (Meng et al., 2022,
[arXiv:2202.05262](https://arxiv.org/abs/2202.05262) and [arXiv:2210.07229](https://arxiv.org/abs/2210.07229));
CounterFact, used here for the other-relation pools, comes from ROME. Learning facts with far less forgetting than
LoRA, by updating only a few memory slots, is also reported for sparse memory finetuning (Lin et al., 2025,
[arXiv:2510.15103](https://arxiv.org/abs/2510.15103)). GRACE ([arXiv:2211.11031](https://arxiv.org/abs/2211.11031)),
WISE ([arXiv:2405.14768](https://arxiv.org/abs/2405.14768)) and AlphaEdit
([arXiv:2410.02355](https://arxiv.org/abs/2410.02355)) are lifelong editors I have not compared against. The
self-learning stream follows SEAL (Zweiger et al., 2025, [arXiv:2506.10943](https://arxiv.org/abs/2506.10943)), in
which the model writes its own training data and learns it by fine-tuning, inside a reinforcement-learning loop that I
did not run. What may be new is the combination: a gated weight edit, with no gradient step on the model's weights,
as the update inside such a loop, which kept the loop going where LoRA's stopped. PopQA is from Mallen et al. (2023,
[arXiv:2212.10511](https://arxiv.org/abs/2212.10511)).

## Where each number comes from

Every record is `results/<run>/results.json`. In the one-round records, `edited.test` holds the scores after learning:
`facts_test.match` (new wording), `facts_learned.match` (taught), and `kept_match` in `same_rel_test` and
`other_rel_test` (known kept); `edited.general` holds WikiText and MMLU. In the stream records, each entry of
`batches` holds `all_earlier_test` (the new wording on every fact before the scored window: 950 of 1,000 in section 2,
900 in section 3, and 500 or 100 for the runs stopped at 600 or 200), `known_kept` (same, other), `general` (every
few batches) and the number switched off (`older_disabled`, or `disabled` in section 5).

| section | numbers | record | produced by |
|---|---|---|---|
| Results | as released | `stream_4b`, `stream_q08`: `base_general` | `run_stream2.sh` |
| 1 | LoRA | `popqa_lora`: `final_last` (epoch 10; no epoch passed the check, so `chosen_epoch` is null) | `run_lora.py --check_every 2` |
| 1 | LoRA + replay | `popqa_lora_replay`: `final_last` | `run_lora.py --check_every 2 --replay 16` |
| 1 | fact neurons | `popqa_L6_v2`; time is `edit.total_seconds` | `run_v2.sh`, step `sefacts_L6_v2` |
| 1 | the 0.8B line | `q08_L5` | `run_q08.sh` |
| 2 | LoRA rows | `lora_stream_q08`, `lora_stream_q08_replay`: last entry of `batches` | `run_lora_stream.sh` |
| 2 | fact-neuron rows | `stream_q08`, `stream_4b`: last entry of `batches` | `run_stream2.sh` |
| 3 | row 1 | `se_single_q08` | `run_single.sh` |
| 3 | rows 2 and 3 | `fair_se_single_q08`, `fair_lora_phr_q08` | `run_fair.sh`, first half |
| 3 | rows 4 and 6 | `lora_single_q08` (WikiText and MMLU from its entry at 500), `lora_single_replay_q08` | `run_single.sh`; both stopped by hand |
| 3 | row 5 | `lora_single_lr2e5_q08` (WikiText and MMLU at 500) | `run_lr2e5.sh`; stopped by hand |
| 4 | LoRA rows | `sl_lora_text_q08`, `sl_lora_qa_q08`, `sl_lora_text_4b`, `sl_lora_qa_4b`: `test`, `train_seconds` | `run_selflearn_lora.sh` |
| 4 | fact-neuron rows, quiz counts | `selflearn_q08`, `selflearn_4b`: `test`, `quiz`, `write`, `seconds` | `run_selflearn.sh` |
| 5 | both rows, the line at 500 | `seal_selfedit_4b`, `seal_lora_4b`: `batches` | `run_fair.sh`, second half |
| 5 | why LoRA stops | `seal_lora_4b_diag`: `quiz_diag` in each entry of `batches` (counts, `raw_examples`, `check_examples`) | `run_diag.sh` |
| 6 | cost table | `cost_s10_p2`, `cost_s20_p2`, `cost_s10_p4`, `cost_s20_p4`: `edit.values_seconds` / 200 and `edited.test` | `run_cost.sh` |
| 6 | keys, one at a time | `keys_s_per_fact` and `values_s_per_fact` in `stream_4b`, `stream_q08`, `se_single_q08`, `fair_se_single_q08` | as above |
| 6 | laptop | `cpu_continual_q08` (the count of 17,698 negative tokens was printed to the run's log, which is not included) | `cpu_continual.py` ([Rerunning](#rerunning)) |
| Fixes, Limitations | 41 switched off | `se_single_q08`: `older_disabled` at 1,000 | `run_single.sh` |

## Other runs in `results/`

| run | what it tried | result |
|---|---|---|
| `popqa_L10_v2` | as `popqa_L6_v2`, at layer 10 (`run_v2.sh`) | 54.7% new wording, 95.2% taught, kept 98.8% / 99.3%, WikiText 16.12, MMLU 70.8%, 728 s |
| `q08_L3`, `q08_L7` | the 0.8B at layers 3 and 7; layer 5 is in section 1 (`run_q08.sh`) | layer 3: 64.0% new wording, 85.5% taught, kept 97.3% / 99.1%; layer 7: 59.0%, 92.0%, kept 100% / 99.1% |
| `popqa_multi_468` | each fact written at layers 4, 6 and 8, values fitted together on 4 prefixes and 2 phrasings (`selfedit_multi.py`, `run_v3.sh`) | 64.0% new wording, 85.7% taught, kept 98.8% / 96.6%, WikiText 16.12, MMLU 70.5%, 1,736 s: below the single layer-6 run |
| `banking77` | the first version (`selfedit.py`): a 77-intent classifier written into the model as gated neurons | stopped after scoring the released model (67.5% of 3,080 test messages); no edit recorded |
| `q08_lora` | LoRA on the 0.8B's 1,000 facts, one round (`run_q08.sh`) | 69.4% new wording, 99.1% taught, kept 48.4% / 61.6%, WikiText 35.43, MMLU 45.3%, 70 s |

## Rerunning

The GPU runs used one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) with Python 3.12.3, torch 2.15.0+cu132,
transformers 5.26.0, peft 0.22.0 and flash-linear-attention 0.6.1, as recorded in the `env` of the LoRA records;
`datasets` and `safetensors` are needed too. `common.py` sets `USE_HUB_KERNELS=NO`, so the installed
flash-linear-attention package is used rather than kernels fetched at load time. The models (Qwen/Qwen3.5-4B,
Qwen/Qwen3.5-0.8B) and public datasets (WikiText-103, MMLU, PopQA for `popqa_build.py`, and banking77 and ARC-Easy
for `selfedit.py`) download from Hugging Face on first use.

Each `run_*.sh` is one of the queues that produced the records, with its paths made relative to this folder:

```bash
cd studies/fact-neurons
bash run_v2.sh                                   # section 1: popqa_L6_v2, then popqa_L10_v2
PY=/path/to/python OUT=/scratch/runs bash run_cost.sh
```

Each step writes `runs/<run>/results.json` and a log in `logs/`; the one-round runs also save the edited checkpoint
in `runs/<run>/merged` (several GB). `run_single.sh` and `run_fair.sh` run two jobs side by side, as they did on the
96 GB GPU; on a smaller GPU, run the two commands one after the other. The scripts read these variables:

| variable | default | meaning |
|---|---|---|
| `KEDIT_MODEL` | `Qwen/Qwen3.5-4B` | the model; `Qwen/Qwen3.5-0.8B` for the 0.8B runs |
| `KEDIT_DATA` | `data/` here | the data folder |
| `KEDIT_FACTS`, `KEDIT_WORDINGS`, `KEDIT_POOLS` | `facts_popqa.csv`, `wordings_popqa.csv`, `pools_popqa.json` | the 4B's files; the 0.8B's end in `_q08` |
| `KEDIT_SET` | `facts` | the only set used here |
| `KEDIT_CODE` | this folder | where `common.py` and `memit.py` are imported from |
| `KEDIT_WORK` | `work/` here | default output of `run_lora.py` and caches of `memit.py`; unused by the commands here |
| `KEDIT_KNOWN` | `known_popqa.json` | `selfedit_any.py --layers auto` only; the file exists for the 0.8B as `known_popqa_q08.json` |
| `KEDIT_N`, `KEDIT_EVAL_N` | unset | optional caps on the facts used and on the facts scored |
| `PY`, `OUT`, `LOGS` | `python`, `runs/`, `logs/` | `run_*.sh` only |
| `REBUILD_DATA` | `0` | `run_q08.sh`: 1 rebuilds the 0.8B's PopQA files (and overwrites them) |

Runs without a launch script, with the arguments recorded in their `args`:

```bash
KEDIT_POOLS=pools.json python selfedit.py --out runs/banking77    # the CounterFact pools, the default at the time
python run_lora.py --check_every 2 --out runs/popqa_lora
python run_lora.py --check_every 2 --replay 16 --out runs/popqa_lora_replay
MACHINE="Apple M5 laptop, 16 GB, CPU only" KEDIT_MODEL=Qwen/Qwen3.5-0.8B KEDIT_FACTS=facts_popqa_q08.csv \
  KEDIT_WORDINGS=wordings_popqa_q08.csv KEDIT_POOLS=pools_popqa_q08.json \
  python cpu_continual.py --layer 5 --facts 20 --extra --threads 10 --out runs/cpu_continual_q08
```

Where a rerun differs from the runs that made the records:

- The code includes both fixes of 5 December. The fact-neuron streams of sections 2 and 3 (`stream_q08`,
  `stream_4b`, `se_single_q08`, `fair_se_single_q08`) ran before the leak fix, so a rerun will not match those rows
  exactly. The laptop run also predates it, but neither of its two facts was switched off.
- Options added during the study default to the earlier behaviour. A record made before an option existed has no key
  for it in `args` (for example `eval_every` and `no_check` in the section 2 streams, and `lr` and `phrasings` in
  `lora_single_q08`).
- `lora_single_lr2e5_q08` ran from `lora_stream_lr.py`, a copy of `lora_stream.py` made before `--phrasings` existed;
  `run_lr2e5.sh` now calls `lora_stream.py`.
- The queues waited for each other on one GPU. Those waits are removed, and each script notes what it waited for.
  `run_seal_stream.sh` never started its two runs: the second half of `run_fair.sh` ran the same commands. Three steps
  left no record: `cost_s40_p4` (stopped after 40 seconds), `stream_s40_p4` (out of GPU memory) and `multi_4to12`
  (never started).
- `run_lora.py` is the version that produced `popqa_lora`, `popqa_lora_replay` and `q08_lora` (with `--seed` and
  `--replay`), apart from its docstring and an option for a later test that no run here used, which is removed; on
  the pod it ran from another folder.
- Two kinds of field are removed from the records: `args.out` (the output folder on the machine that ran them) and,
  in ten one-round records, unused fields that held only zeros. Nothing else is changed.

## Data and licences

`data/` holds the files the runs read.

| file | what it is |
|---|---|
| `facts_popqa.csv`, `wordings_popqa.csv` | the 1,000 PopQA facts Qwen3.5-4B answers wrongly (`id`, `relation`, `subject`, `question` in the taught wording, `answer`, and `refs` with every accepted answer), and each fact's check and test wordings |
| `pools_popqa.json` | known facts for the 4B: 356 and 344 PopQA facts it answers correctly (`same_rel_check`, `same_rel_test`), and 240 and 240 CounterFact facts on other relations |
| `facts_popqa_q08.csv`, `wordings_popqa_q08.csv`, `pools_popqa_q08.json` | the same for Qwen3.5-0.8B (same-relation pools of 337 and 363) |
| `known_popqa_q08.json` | 700 PopQA facts the 0.8B answers correctly, for the layer scan of `selfedit_any.py` |
| `popqa_summary.json`, `popqa_summary_q08.json` | what `popqa_build.py` found: 14,230 usable PopQA questions, of which the 4B answers 2,463 correctly and the 0.8B 1,646 |
| `pools.json` | the CounterFact pools alone, read by `selfedit.py` and by `popqa_build.py` |
| `protect.json` | 3,000 CounterFact subjects with a prompt each, none of them in the pools; `run_lora.py --replay` trains on the model's own answers to them |

`popqa_build.py` made the PopQA files from the PopQA test split. There is no `known_popqa.json` for the 4B: its files
were built before `popqa_build.py` wrote that file.

**PopQA** (Mallen et al., 2023). The Hugging Face dataset `akariasai/PopQA` states no licence on its card. Its source
repository, [github.com/AlexTMallen/adaptive-retrieval](https://github.com/AlexTMallen/adaptive-retrieval), which
hosts the same data (`data/popQA.tsv`) and links to the Hugging Face copy, is released under the MIT License
(copyright 2023 Alex Mallen). The questions are generated from Wikidata, whose structured data is CC0.

**CounterFact** (the other-relation pools, `pools.json`, `protect.json`) comes from ROME (Meng et al., 2022), released
under the MIT License at [github.com/kmeng01/rome](https://github.com/kmeng01/rome).

The code in this folder is Apache-2.0, like the rest of the repository.

## Files

- `selfedit_facts.py`: keys and values, one round (sections 1 and 6).
- `selfedit_stream.py`: the stream, and one fact at a time (`--no_check` for the single question) (sections 2 and 3).
- `lora_stream.py`: LoRA as a stream and one fact at a time (`--replay`, `--lr`, `--phrasings`).
- `selflearn.py`, `selflearn_lora.py`: self-learning from single sentences, one round (section 4).
- `selflearn_stream.py`: self-learning as a stream (`--method selfedit|lora`), with the quiz diagnostics (section 5).
- `cpu_continual.py`: one fact at a time on a CPU (section 6).
- `selfedit_multi.py`: one fact written at several layers (`popqa_multi_468`).
- `selfedit.py`: the first version, a banking77 classifier written as gated neurons (`banking77`). It also holds the
  helpers the other scripts import (`Neurons`, `constant_direction`, `log`, `save`) and puts `KEDIT_CODE` on the path.
- `ffn_adapter.py`, `selfedit_any.py`: any architecture (dense, mixture-of-experts, LFM2); written, never run.
- `common.py`: model loading, prompts, greedy answers, string-match scoring, the test sets, WikiText and MMLU.
- `memit.py`: a MEMIT implementation (Meng et al., 2022); this study uses only its `subject_last_token`.
- `popqa_build.py`: builds the PopQA files in `data/`.
- `run_lora.py`: the LoRA arm for the LoRA rows of section 1 and for `q08_lora`.
- `run_*.sh`: the launch queues; `results/`: the records; `data/`: the data.

## Availability

The code, the data and every record are in this folder. Not published: the merged checkpoints (several GB each) and
three LoRA adapters, which the commands above rebuild.
