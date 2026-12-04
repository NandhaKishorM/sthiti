# Imprint: keeping what reading a fact does to a model's answer

December 2026. Qwen3.5-4B, one RTX PRO 6000 (96 GB), and a 16 GB Apple M5 laptop for the CPU run.

**In short.** A language model can already use a fact the moment the fact is in front of it: give Qwen3.5-4B the
sentence "Lotte Tarraen was born in Vienna" and it answers "In which city was Lotte Tarraen born?" correctly every
time, in any wording. Imprint keeps that effect after the sentence is gone. With three forward passes and no gradient,
it records what reading the fact changes inside the model at the moment it answers, and replays that when a later
question names the same subject. No weight changes, and a question that names no stored subject runs exactly as on
the original model. Imprint is a memory beside a frozen model, the family of GRACE, WISE and SERAC (see
[Related work](#related-work)). What is new is where its stored values come from, the model's own reading of the fact
set against its reading of "I don't know", and the token-by-token replay of the answer. It stores the effect of
reading on the kind of question it was taught; whether the model can use the fact beyond that question is not yet
tested.

**What I found.** On 1,000 new facts, Imprint stored in 8.7 seconds what LoRA fine-tuning learned in 131 seconds, and
answered new wordings of the questions slightly better (98.6% against 97.7%). WikiText perplexity and MMLU stayed
identical to the released model's, while LoRA kept only 49% and 64% of the real facts the model knew. For Imprint
that part is guaranteed by construction: the new facts are about invented names, which no real question contains, so
it measures what LoRA's training costs, not something Imprint earned. The gap grew with the data: at
5,000 facts Imprint answered 98.8% after 44 seconds of learning and LoRA 96.3% after 650 seconds of training, with
LoRA keeping 34% and 50% of the real facts and its MMLU falling from 70.8% to 60.3%. At 10,000 facts Imprint answered
98.3% after 87 seconds and LoRA 95.2% after 1,286 seconds, with LoRA's MMLU at 49.8% and its perplexity doubled. On subjective
views Imprint was ahead (76.0% of answers with every detail right, against at most 70.5% for LoRA); on long company
profiles it was behind (29.3% against 45.8%, and 84.9% of the details against 88.5%), though it got every founding
year, city and chief executive right, where LoRA got the year wrong more often than right. Deleting 100 stored facts took 5
milliseconds and changed no other answer. On a 16 GB laptop with no GPU, Imprint stored 100 long profiles in 10.3
minutes, less than the 12.9 minutes LoRA needed for a single epoch on the same machine; the 10 epochs LoRA was given
on the GPU would take about 2.2 hours there.

**What is not shown yet.** These tests compare Imprint with fine-tuning, the comparison this work set out to make.
They do not compare it with its own family (GRACE, WISE), or with the simplest rival: use the same name match to
fetch the fact's text and put it in the prompt, which the in-context numbers below suggest would be right every time
for about 24 extra tokens and 50 bytes of storage per fact, against Imprint's 191 KB. Nor do they test another
question about a stored name (a stored person's profession, when only the birthplace is stored), two-step questions
(the country of the stored birthplace) or reversed ones. Those runs are next, and this page will report them
whichever way they go.

## How it works

Storing one fact (a question, its answer, and the name it is about) takes three forward passes of the frozen model:

1. **The plain question.** The state at every token of the name, at an early layer, is the fact's key: how the
   model represents this name, which is nearly the same in any wording of a question about it.
2. **The question after reading the fact** (an earlier turn in which the model answered it), with the answer fed in
   token by token. The states at a late layer (24 or 28 of 32) along the answer are what the model holds while it
   knows the fact.
3. **The same after reading "I don't know."** Subtracting it from (2) leaves what reading the fact changed.

Recall is a small module beside the model. At the early layer every position of the prompt is compared with the
stored names; if one is clearly present (the mean, over its tokens, of the best match in the prompt), that one fact
is the one being asked about. At the position where the answer starts, twice the fact's first reading difference is
added at the late layer. While the model's answer follows the stored answer (a pointer re-aligns when the model skips
or swaps a word), each next position is moved to the state the model had while answering after reading. If no stored
name is in the prompt, nothing is added at all.

Two choices are made from data the method is allowed to see, never from the test wording. The layer that recognises
names comes from a scan of layers 2 to 24 for the best match between the taught wording and a check wording: it chose
layer 2 for short facts, 6 for long profiles and 4 for subjective views. The late layer comes from the check below,
which chose layer 28 for short facts and long profiles and 24 for subjective views, each with a name-match threshold
of 0.8.

**The check.** Every candidate setting is scored on the check wording of the new facts and on real facts the model
already knows, and kept only if it fixes clearly more answers than it breaks (F > B and F − B ≥ 2√(F + B)) and does
not clearly hurt the real facts on their own. Answers are scored by string match: the reference answer for short
facts, each detail for long ones. The same rule picked LoRA's epoch.

## The data

- `data/facts.csv`: 1,000 facts about invented people, companies, organisations and products, 8 relations x 125
  (headquarters city, birthplace, profession, native language, founding year, instrument, sport, maker). The
  subjects are made up, so the model cannot know any of them; the answers are real words it knows.
- `data/wordings.csv`: two more wordings of every question. The check wording is used only by the check; the test
  wording is used only for the final scores.
- `data/facts_5k.csv`, `data/facts_10k.csv`: larger sets for scaling.
- `data/long.csv`: 400 invented companies, each a three-sentence profile (industry, founding year and city, product,
  chief executive). `data/subjective.csv`: 400 invented people, each a view on a topic with a reason.
- `data/pools.json`: real CounterFact subjects with their true answers, asked in the same wordings (same relations)
  and on other relations (capitals, official languages, continents, countries), split so no subject is in both the
  check and the test half. `data/protect.json`: 3,000 other CounterFact subjects for the MEMIT reference.

## Results

Every number is on the test wording, which nothing used for learning or for choosing settings ever saw. "Real facts
kept" is the share of the real CounterFact facts the released model answered correctly that are still answered
correctly, on the same relations as the new facts and on other relations. LoRA is PEFT with rank 16, alpha 32,
dropout 0.05 on every linear layer of the decoder (32.5 million parameters), AdamW at 2e-4 with a cosine schedule,
batch 16, loss on the answer tokens only, 10 epochs.

### 1,000 new facts

| | taught wording | test wording | real facts kept | WikiText ppl | MMLU | learning time | GPU memory while learning |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B as released | 1.0% | 1.0% | | 16.08 | 70.8% | | |
| **Imprint** | **100%** | **98.6%** | **100% / 100%** | **16.08** | 70.8% | **8.7 s** | **14.7 GB** |
| LoRA, rank 16, 10 epochs | 99.7% | 97.7% | 49.2% / 63.8% | 16.76 | 72.3% | 131 s | 22.1 GB |
| LoRA, rank 64, 30 epochs | 100%\* | 66.2%\* | 1.5% / 0%\* | 74,102,071 | 23.5% | 406 s | 23.5 GB |

\* The rank-64 run memorised the taught questions but repeats each answer ("ViennaViennaVienna..."), so these count an
answer as right when it starts with the right word. It broke the model: perplexity 74 million and MMLU below chance.
Training LoRA harder does not catch up; rank 16 for 10 epochs is its best showing here. The check rejected every LoRA
epoch on these facts: at epoch 10 it broke 147 real facts and fixed 25.

### As the data grows

Scores are on a fixed 1,000 of the facts learned.

| facts learned | Imprint learning | Imprint, test wording | Imprint, real facts kept | LoRA training (10 epochs) | LoRA, test wording | LoRA, real facts kept | LoRA MMLU |
|---|---|---|---|---|---|---|---|
| 1,000 | 8.7 s | 98.6% | 100% / 100% | 131 s | 97.7% | 49.2% / 63.8% | 72.3% |
| 5,000 | 43.7 s | 98.8% | 100% / 100% | 650 s | 96.3% | 33.5% / 49.7% | 60.3% |
| 10,000 | 87.4 s | 98.3% | 100% / 100% | 1,286 s | 95.2% | 31.5% / 48.3% | 49.8% |

Imprint's learning time is linear, 8.7 ms per fact, and its GPU memory while learning was 14.7, 16.4 and 18.5 GB
(LoRA's was 22.1 GB at every size). Its WikiText perplexity and MMLU stayed at 16.08 and 70.8% at every size; LoRA's
perplexity went to 16.76, 21.49 and 32.76. The check rejected every LoRA epoch at every size. With 3 epochs instead of
10, LoRA on 10,000 facts reached 17.3% after 388 seconds.

### Long descriptions and subjective views (400 each)

| | every detail right | share of the details | real facts kept | WikiText ppl | MMLU | learning time |
|---|---|---|---|---|---|---|
| Long profiles, as released | 0% | 0.9% | | 16.08 | 70.8% | |
| Long profiles, **Imprint** | 29.3% | 84.9% | **100% / 100%** | **16.08** | 70.8% | **4.7 s** |
| Long profiles, LoRA | **45.8%** | **88.5%** | 69.2% / 81.4% | 32.26 | 71.5% | 53 s |
| Subjective views, as released | 0% | 1.1% | | 16.08 | 70.8% | |
| Subjective views, **Imprint** | **76.0%** | **88.0%** | **100% / 100%** | **16.08** | **70.8%** | **4.3 s** |
| Subjective views, LoRA (epoch 8, the check's pick) | 66.3% | 67.6% | 83.1% / 92.4% | 21.75 | 68.3% | 46 s |
| Subjective views, LoRA (epoch 10) | 70.5% | 71.5% | 82.6% / 93.1% | 21.73 | 68.8% | 57 s |

Per detail, out of the 400 test questions:

| | industry | founding year | city | product | chief executive |
|---|---|---|---|---|---|
| Imprint | 129 | **400** | **400** | 369 | **400** |
| LoRA | **397** | 189 | 398 | **397** | 389 |

Why long profiles lag: Imprint answers the way the model answers right after reading the profile, and with the
profile in front of it Qwen never repeats it word for word (0 of 60). Imprint got every founding year, city and chief
executive right; its misses are the industry word, where my generator chose industries that contradict the company's
name ("Rorvein Robotics is a food company") and the model puts in its own word instead. LoRA memorises the sentences
but got the founding year wrong more often than right, and it doubled the model's perplexity on ordinary text.

### On a laptop CPU

Apple M5 with 16 GB, no GPU, the same 100 long profiles for both methods. Weights are stored in bf16 and multiplied in
fp32 (on this CPU PyTorch multiplies bf16 at 1.9 GFLOPS and fp32 at about 1,770), the same way for both.

| | time | peak memory |
|---|---|---|
| Imprint: store all 100 profiles (300 forward passes) | **10.3 min** | 9.0 GB |
| LoRA: one training step (4 profiles, forward and backward) | 31 s | 11.1 GB |
| LoRA: one epoch (25 steps) | 12.9 min | |
| LoRA: 10 epochs, as on the GPU (250 steps) | about 2.2 hours | |

LoRA's times come from 18 timed steps (31.0 s each once warm; the first two took 49 and 45 s). A first Imprint run
took 12.4 minutes with less free memory. Other applications were open in both cases, so the machine was short of
memory and these are not best-case times. Both methods fit in 16 GB; Imprint finished its whole job before LoRA
finished one pass over the data.

### Deleting facts

Imprint stored 1,000 facts, then 100 of them were deleted (their keys and stored states removed).

| | |
|---|---|
| time to delete 100 facts | 5 ms |
| deleted facts answered right, before / after | 100% / 0% |
| deleted questions now answered exactly as the released model answers them | 99 of 100 |
| the other 900 facts answered right, before / after | 98.4% / 98.4%, every answer identical |
| real facts | every answer identical |
| storing the 100 again | 1.5 s, all 100 answered right |

The one exception is a near-identical name: with "the Thouskeiell Conservatory" deleted, its question matched the
stored "the Thouskeiani Foundation" and got that fact's year (2014, where the released model says 1880). The
comparison is made in the same batches: answering the 100 questions in a batch of their own changes the arithmetic
enough to flip 3 of the released model's own answers. With fine-tuning, removing what was learned means training
again or going back to the old weights.

### The facts in the prompt instead

The same model with the facts given as text, 300 facts, test wording:

| | test wording | prompt tokens per question | seconds per question | real facts kept |
|---|---|---|---|---|
| no facts | 0.7% | 47 | 0.007 | |
| the right fact in an earlier turn | 100% | 71 | 0.006 | |
| all 1,000 facts in the prompt | 100% | 11,172 | 0.686 | 70.6% |
| Imprint | 98.6% | 47 | | 100% / 100% |

Reading is the ceiling: with the right fact in front of it the model is always right. Imprint reaches 98.6% with no
fact text in the prompt; its name match retrieves stored states instead. Putting every fact in the prompt is as
accurate, but it costs 236 times the tokens on every question, is 95 times slower, and still breaks 29% of the real
facts. The fairer rival is the right fact alone, fetched by the same name match Imprint uses and placed in an earlier
turn: about 24 extra tokens per question and about 50 bytes per fact. That comparison has not been run yet.

### What each part does

1,000 facts, the late layer at 28 and the threshold at 0.85, one part changed at a time:

| | taught wording | test wording | real facts kept |
|---|---|---|---|
| the full method (as the check chose it: names at layer 2, threshold 0.8) | 100% | 98.6% | 100% / 100% |
| no playback after the first answer token | 75.6% | 71.2% | 100% / 100% |
| no control reading (the value is the reading of the fact alone) | 81.8% | 79.3% | 100% / 100% |
| no name trigger (fires on every prompt) | rejected by the check, which saw it keep 2.6% / 1.8% of the real facts | | |
| names recognised at layer 4 | 100% | 92.5% | 100% / 100% |
| names recognised at layer 16 | 100% | 80.8% | 100% / 100% |
| the first version (keys from the last token of the name at layer 8, earlier playback, no replay) | 100% | 95.1% | 100% / 100% |

On long profiles, playback without replay (adding differences instead of moving to the reading state) got 12.0% of
the answers fully right and 56.5% of the details, against 29.3% and 84.9% with replay.

### Existing weight editing, for reference

MEMIT and AlphaEdit write facts into the MLP weights in closed form, the best-known way to add facts without
fine-tuning. At 1,000 facts, under the same check: MEMIT (λ = 10,000) learned 75.6% on the check wording and broke 33
real facts while fixing 18; AlphaEdit learned 85.1% and broke 36 while fixing 18. Both were rejected. The one setting
the check kept, MEMIT with λ = 50,000, learned 25.0%.

## How it was found

The record matters more than the result, so here are the steps, each measured on 200 facts:

- Reading a fact in context answers the held-out wording 100% of the time. That is the ceiling.
- Copying the name's state after reading into a plain question works 0 to 11% of the time at every layer: the
  knowledge from reading does not sit in the representation of the name.
- The reading difference at the answer position carries over to a new wording at layers 24 to 28 (71 to 73%) and not
  before: the model settles what it will answer late.
- Independent units that each fire on their own fact piled up and broke real facts (at most 40%). One fact at a time,
  fired by its name: 69 to 71% with no damage. Replaying the answer token by token fixed multi-token answers (years
  from 0% to 94%) and layer 28 reached 96.5%. Keys from every token of the name, not only the last, fixed confusions
  between names that end in the same word ("... Analytics", "... projector"). Following the stored answer instead of
  stopping at the first different token, and replaying the state rather than adding a difference, fixed long and
  subjective answers (long from 10% to 85% of details, subjective from 11% to 86%).
- Two ideas that did not help: replaying at the last layers (30 or 31) instead of 28, and taking an unexpected word
  as inserted before taking it as swapped (2 points better on long answers, but it doubles words).

## Related work

Imprint is not the first memory beside a frozen model, and its strongest properties come from that design, not from
anything new in it.

- **Key-value memories beside a frozen model.** GRACE (Hartvigsen et al., NeurIPS 2023) keeps a codebook at one layer:
  keys are cached activations, a value replaces the layer's output when an input falls inside a key's radius, and
  otherwise the frozen model runs untouched. Imprint has the same shape, so leaving unrelated questions alone and
  deleting a fact in milliseconds are properties of this family. GRACE learns its values by gradient descent; Imprint
  takes them from the model's reading of the fact. WISE (Wang et al., NeurIPS 2024) routes between the model's own
  memory and a side memory; SERAC (Mitchell et al., ICML 2022) retrieves stored edits and answers with a separate
  counterfactual model.
- **The fact in the prompt.** IKE (Zheng et al., EMNLP 2023) edits knowledge with in-context demonstrations; reading
  the fact in context is the ceiling Imprint is measured against here.
- **Activations from context, without gradients.** Steering vectors from contrasted activations (ActAdd, Turner et
  al. 2023; CAA, Rimsky et al., ACL 2024), and SAKE (Scialanga et al., ACL 2025), which steers activations to edit
  knowledge. DIEKÆ (Galatolo et al. 2024) injects differences into each layer from encoders trained without
  back-propagating through the model. InComeS (Li et al. 2025) compresses each edit into the key-value cache of a gist
  token that the model selects from. COLD-Steer (Sharma and Trivedi, ICLR 2026) steers activations by estimating,
  without training, what a gradient step on in-context examples would change.
- **Weight editing.** MEMIT (Meng et al., ICLR 2023) and AlphaEdit (Fang et al., ICLR 2025), run above as a reference.

What I have not seen elsewhere: the stored values as the model's reading of a fact minus its reading of "I don't
know" (79.3% without the contrast, 98.6% with it); replaying the late-layer state token by token along the answer,
with a pointer that re-aligns when the answer drifts (years from 0% to 94%); and the diagnostic that knowledge from
reading sits at the answer position, not in the representation of the name (0 to 11% against 71 to 73%). The search
behind this list was targeted, not exhaustive. Benchmarks that test whether an edit is used beyond its own question,
MQuAKE (Zhong et al., EMNLP 2023) for two-step questions and RippleEdits (Cohen et al., TACL 2024) for knock-on
facts, have not been run.

## Limitations

- **"Real facts kept" is guaranteed here.** The new facts are about invented names, and no real question contains
  them, so nothing fires. The locality tests that mean something are not run yet: another question about a stored
  name, and edits to real subjects.
- **Another question about a stored name** is untested. The stored value is added whenever the name appears, so
  asking a stored person's profession, when only the birthplace is stored, may get the birthplace.
- **Use beyond the taught question** (two-step, reversed and knock-on questions) is untested. Imprint replays the
  answer to the question it was taught, which suggests it will not pass them, where the fact in the prompt does.
- **Near-identical names** can fire the wrong fact: one case in the deletion test.
- **Missing baselines:** GRACE, WISE, SERAC, and the fact fetched by name into the prompt.
- **Storage.** The stored states take 191 MB for 1,000 short facts (fp16) and about 1 MB per long profile or view, and
  they grow with every fact: 1.8 GB at 10,000 facts. A LoRA adapter is 65 MB however much it learned, and the fact's
  text is about 50 bytes. Compressing the states is the next step.
- Long text comes back the way the model says it after reading, not word for word: with a profile in context, the
  model itself never repeated it verbatim (0 of 60) and dropped 13 to 35% of each kind of detail.
- Recall is keyed on a name. A question that never names its subject (a pronoun, an alias) does not fire.
- One fact per name in this data; several facts about the same name share one key and are not yet separated.
- The facts are invented and the questions templated. Real documents are the next test.
- One model (Qwen3.5-4B). LoRA was run with one recipe and one seed, and no general data mixed into its training,
  which would likely reduce its damage. Answers are scored by string match, so a right answer in other words counts
  as wrong for both methods.

## Reproduce

```
KEDIT_SET=facts python run_imprint.py --out results/imprint
KEDIT_SET=facts python run_lora.py --out results/lora
KEDIT_SET=long python run_imprint.py --out results/imprint_long
KEDIT_SET=subjective python run_imprint.py --out results/imprint_subjective
KEDIT_FACTS=facts_5k.csv KEDIT_WORDINGS=wordings_5k.csv KEDIT_EVAL_N=1000 KEDIT_SET=facts python run_imprint.py --out results/imprint_5k
KEDIT_SET=facts python forget_test.py --out results/forget
KEDIT_SET=facts python run_icl.py --out results/icl
KEDIT_SET=facts python run_memit.py --out results/memit
python cpu_run.py --rows 100 --eval_rows 24 --lora_minutes 0     # the laptop: Imprint
python cpu_lora_time.py --minutes 15                              # the laptop: LoRA steps
```

The data is in `data/`; `facts.py`, `facts_long.py` and `pools.py counterfact.jsonl` rebuild it. `results/` holds the
result file of every run in the tables. `USE_HUB_KERNELS=NO` is set in `common.py`: transformers 5.26 otherwise
fetches a linear-attention kernel from the Hub at load time. On Blackwell GPUs flash-linear-attention needs Triton
3.7 or newer (torch 2.15 ships 3.9).
