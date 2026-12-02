# How Sthiti works

Sthiti lets a frozen language model keep learning from questions whose answers are known, with no gradient
descent. What it learns is written into the model's own forward pass as small, separate lessons, and a lesson is
kept only after it has passed a check on questions it was never fitted on. The code is in `sthiti/`; the numbers
below refer to the run in `results/growlever4`.

## The setting

A frozen model (Qwen3.8-27B, bfloat16) answers multiple-choice questions shown as a record, an instruction and
lettered options, followed by an empty thinking block, so its answer is the first token it writes: one capital
letter (`sthiti/model.py`). Its probability for each offered letter is its answer. From the same forward pass
Sthiti reads the hidden state at the last token of each option line, at layer 46 of 64: the state just after the
model read that option.

The world grows. Each round brings new questions with known answers, generated physics and biology here
(`sthiti/worlds.py`), doubling: 384, 768, 1,536, 3,072, 6,144, 12,288.

## Probes, in closed form

Everything Sthiti learns is learned by probes over those hidden states (`sthiti/probe.py`). A probe is a
regularised linear discriminant in a whitened principal subspace:

1. standardise each feature; find the top k principal directions (k about 4·√n for n examples, at most 1,024),
   with a randomised range finder on at most 4,000 rows;
2. project onto them and scale each to unit variance;
3. take each class's mean and the pooled within-class covariance, shrunk 30% toward a multiple of the identity;
4. score a class by −(z − m_k)ᵀ S⁻¹ (z − m_k) / 2 + log prior_k;
5. divide the scores by one temperature chosen on three held-out folds, counting 1/(m+2) of each held-out example
   as if the runner-up were right, so a perfect held-out record cannot leave the probe at certainty.

With a shared covariance the two-class log-odds is exactly linear in the state: `log-odds(h) = w · h + c`
(`Probe.linear`). Fitting is a few sums and one matrix inverse.

Three probes are fitted each round, on the states of every question so far, read through the model as it now
stands (lessons included):

| Probe | Says | Trained on |
|---|---|---|
| right, `lo_r` | this option is the right answer | right options against wrong ones |
| pick, `lo_p` | the model, as it now stands, will pick this option | the option it picks against the others |
| subject, `lo_f` | this option belongs to the subject being learned | the world's options against 2,000 out-of-subject questions (MMLU-Pro practice), balanced |

The right probe is wrapped in an `OptionJudge` (`sthiti/judge.py`): the options of a question compete by softmax
over their log-odds, and that corrects the model's own answer rather than replacing it, by redistributing the
model's probability over the offered options in proportion to `p_model^a · p_judge^b`, with (a, b) chosen by
five-fold held-out accuracy over questions, a temperature on the same held-out rows, and the correction trusted
only if it fixes clearly more of the model's mistakes than it makes. This judge is the learner; how far it beats
the model is how much there is left to teach.

## The lever

The direction a lesson pushes in is measured, not assumed. Through the model as it now stands, Sthiti takes the
gradient of log p(right letter | offered letters) at the answer position with respect to each option's state at
layer 46, as the right option's gradient minus the mean of the wrong options', and averages it over 384 world
questions (`sthiti.lessons.lever`). The result is scaled to half the distance between the mean right and mean
wrong states.

This choice is the difference between steering that works and steering that does not. The direction that merely
separates right options from wrong ones has a cosine of 0.1 to 0.2 with the lever; pushed with the learner's
judgement, it moved the model to 78.7% where the lever reached 82.2%, and given the true labels the lever moved
the model to 99 to 100% (`results/growlever`).

## A lesson

At the last token of each option, at layer 46, every kept lesson is applied in order (`sthiti.lessons.Lessons`):

    h  ←  h + g · tanh((lo_r(h) − lo_p(h)) / 2) · σ(lo_f(h)) · d

- `lo_r − lo_p` is the part the model is missing: zero where the model already agrees with what is right,
  positive for a right option it would pass over, negative for a wrong option it would pick. Pushing the whole
  judgement instead (`--signal full`) re-pushes what the model already has, overshoots, and stalled after two
  lessons.
- `σ(lo_f)` fades the lesson out on other subjects. Without it (`--gate none`) GPQA fell seven points.
- `d` is the lever; `g` is the strength.

A lesson is a few dot products per option. Each is stored separately (`lessons.pt`: `d, w, c, wp, cp, wf, cf, g`),
so any lesson can be listed, tested on its own, or removed.

## The check

Strengths g ∈ {0.5, 1, 2, 4} are tried on a fixed check set of 2,400 questions never learned from. Against the
model as it stands, a strength qualifies if it fixes clearly more answers than it breaks,

    fixed > broken  and  fixed − broken ≥ 2·√(fixed + broken),

and if, on 300 out-of-subject questions, it is not clearly worse: `broken − fixed < max(2·√(fixed + broken), 1)`.
The best qualifying strength is kept. If none qualifies, the round adds no lesson. The check set size matters: with
600 questions, real gains of about one point could not be told from noise and learning stopped after three lessons;
with 2,400 it continued to five.

## One round

1. Score the new questions before learning from them: the original model, the model with its lessons, and the
   model with its learner beside it.
2. Read every question so far through the model as it now stands.
3. Fit the three probes; measure the lever.
4. Try the strengths at the check; keep the best qualifying lesson, or none.
5. Score GPQA Diamond, MMLU-Pro (560) and HLE (142 multiple-choice) through the model as it now stands.

## Properties and limits

- No gradient descent: the probes are closed form, and the one gradient per round only measures a direction.
- Checked, confined and removable: every lesson passed the check, acts only in its subject, and can be undone.
- The model cannot pass its learner: learning stops when the model reaches what the learner knows (85.0% against
  86.1% in round six).
- No new knowledge: the learner reads what is already in the model's state, so Sthiti moves knowledge the model half
  had into its answers.
- Multiple choice only, for now: lessons act at each option's last token. Applied at every token (`--where all`),
  the earlier, simpler push was weaker.
