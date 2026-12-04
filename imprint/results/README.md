# Result files

One file per run in the tables of [../README.md](../README.md), with the string-match scores, timings and settings
each run recorded. `*_answers.json` holds every
answer the model gave on the test sets, before and after learning, with its string-match score.

| File | Run |
|---|---|
| `imprint_1k.json`, `lora_1k.json`, `lora_1k_rank64_30epochs.json` | 1,000 facts |
| `imprint_5k.json`, `lora_5k.json`, `imprint_10k.json`, `lora_10k.json`, `lora_10k_3epochs.json` | 5,000 and 10,000 facts, scored on a fixed 1,000 |
| `imprint_long.json`, `lora_long.json` | 400 long company profiles |
| `imprint_subjective.json`, `lora_subjective.json` | 400 subjective views (LoRA's epoch 8 answers in `lora_subjective_epoch8_answers.json`) |
| `ablation_*.json`, `imprint_1k_first_version.json` | one part of the method changed at a time |
| `memit_1k.json` | MEMIT and AlphaEdit at 1,000 facts |
| `in_context.json` | the facts given in the prompt instead |
| `forget.json`, `forget_why.json` | deleting 100 of 1,000 learned facts, and the one deleted answer that changed |
| `cpu_imprint.json`, `cpu_imprint_first_run.json`, `cpu_lora_steps.json` | the laptop CPU |
| `imprint_200_public_code.json` | the code in this folder, run as published on 200 facts |

In every file `chosen` (a setting) and `chosen_epoch` (a LoRA epoch) are the choices of the check described in the
README, applied to the check scores recorded in the same file. `final` (Imprint) and `final_last` / `final_chosen`
(LoRA) hold the test scores. Timings are wall-clock seconds on one RTX PRO 6000 unless the file says otherwise.
