# Results

All runs on Qwen3.8-27B, one NVIDIA B200, 2 December 2026. "New questions" are scored before the system has
learned from them. Benchmarks, never learned from: GPQA Diamond (198), MMLU-Pro (560 scored), HLE multiple choice
(142). Two identical runs differ by a few benchmark questions (GPU kernels are not bit-deterministic).

The four runs here produced the record; each folder holds `results.json`, the run log and, where lessons were kept,
`lessons.pt`. They were run with an earlier copy of this code whose probe and judge give identical outputs to
`sthiti/probe.py` and `sthiti/judge.py` (checked to zero difference on the same inputs) and whose question generators
produce identical questions.

## Sthiti: `results/growlever4`

`python -m sthiti_v1.run` (the defaults): lessons at layer 46 along the lever, missing part only, subject gate, a
2,400-question check set, six rounds. 45 minutes.

| Round | New | Original | With lessons | Learner beside it | Check set before → after | Fixed / broken | Kept |
|---|---|---|---|---|---|---|---|
| 1 | 384 | 78.6% | 78.6% | - | 74.1% → 78.5% | 174 / 68 | yes |
| 2 | 768 | 72.5% | 77.2% (+4.7) | - | 78.5% → 82.2% | 153 / 64 | yes |
| 3 | 1,536 | 73.0% | 80.9% (+7.9) | 82.9% | 82.1% → 83.5% | 105 / 70 | yes |
| 4 | 3,072 | 73.3% | 81.5% (+8.1) | 83.7% | 83.6% → 84.9% | 85 / 53 | yes |
| 5 | 6,144 | 75.5% | 84.6% (+9.1) | 86.1% | 84.9% → 86.0% | 79 / 51 | yes |
| 6 | 12,288 | 74.2% | 85.0% (+10.7) | 86.1% | 86.3% (no lesson) | 76 / 78 | no |

Benchmarks, start → after five lessons: GPQA 48.0 → 47.5, MMLU-Pro 60.2 → 60.0, HLE 14.1 → 14.8. Each kept
lesson changed at most 3 of the 300 out-of-subject check questions, and broke at most one.

## The road to it

| Run | What changed | With lessons, on new questions | Benchmarks |
|---|---|---|---|
| `growlever3` | the defaults with a 600-question check set | +4.6, +7.9, +9.3, +7.8; 3 lessons, then gains of about one point too small for 600 questions to confirm | GPQA 48.0, MMLU-Pro 60.4, HLE 14.8 (flat) |
| `growlever2` | `--signal full --gate none`, 600-question check | +5.9, +7.4, +7.1, +6.4; stalled at 2 lessons | GPQA 49.0 → 41.9, MMLU-Pro 61.1 → 58.4 |
| `growlever` | the lever test: one learner, 600 unseen questions, four directions, two signals, two placements | alone 72.8%; learner beside 84.0%; pushed along the lever 81.8% (layer 46) / 82.2% (layer 31); along mean right − mean wrong 79.7% / 78.7%; true labels along the lever 100% / 99.2%; at every token 79.5% / 78.8% | - |

## Before the lever

Earlier attempts in the same two days, run with internal code that is not part of this repository, are reported
here for the record. All of them kept the learning beside the model, or failed to move it in:

| Attempt | Result |
|---|---|
| A learner beside the model, judging options from layers 31 and 46, as the world doubled to 32,512 tasks | Real and lasting gains on new tasks (physics +6.3 to +12.4, biology +4.7 to +9.6, programs +3.9 to +8.6, knowledge +1.4 at the end); MMLU-Pro with the learner 61.1 → 64.3; the model alone unchanged; nothing forgotten |
| Writing the learner's corrections into the weights as closed-form key-value edits (one layer, up to 4× the width) | Every answer stored, no help on any new question: the edited model alone matched the original (67.0 vs 66.9; 65.8 vs 65.8) |
| Steering along the learner's own direction, inside a layer, for every input | Broke more than it fixed in every round and at every strength (for example 10 fixed, 24 broken) |
| A curriculum of program levels 1 to 6 | Real transfer to each harder level (+3.1 to +6.8), but a constant head start, not a growing one |
| A learner over the answer position, with letters as classes | No signal |

## What the numbers say

1. A learner reading the model's own state knows more than the model says, and that holds on new questions.
2. Closed-form key-value edits store answers but do not help new questions.
3. The direction that separates right from wrong does not move the answer; the direction the answer follows does,
   almost completely.
4. Pushing the whole judgement overshoots and stalls; pushing only the disagreement with the model's own pick,
   gated to its subject, keeps stacking and leaves other subjects alone.
5. Learning stops at the learner's level, and each lesson adds less than the one before (4.4, 3.7, 1.5, 1.3, 1.2
   points on the check set): steady, not accelerating.
