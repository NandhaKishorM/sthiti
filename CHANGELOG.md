# Changelog

## 2.1.1 (5 December 2026)

Measured on Qwen3.5-0.8B on 5 December 2026; every number below is in
[studies/continual](studies/continual/README.md) with its result file.

- **40 fitting steps per fact instead of 20.** On the parity run (1,000 PopQA facts the model had wrong, one at a
  time), earlier facts asked in a new wording at the end went from 53.0% to 66.0%, and the taught wording from 82.9%
  to 95.3%; facts it already knew stayed at 98.0% and 99.1% (98.4% and 99.1% before), MMLU 47.8% (47.3%; 48.3% before
  any learning). On the first 1,000 facts of the WikiBigEdit stream, the taught wording went from 59.5% to 91.9%,
  WikiBigEdit's rephrasings from 48.6% to 78.5% and its persona wordings from 25.4% to 47.5%, with 94.8% of nearby
  known facts kept (95.1%). Each fact takes about twice as long: 2.8 s against 1.45 s on an RTX PRO 6000.
- **Common words are refused as subjects.** A subject that is a question word or other function word, or that
  appears in more than 5% of the ordinary text read at calibration, raises `ValueError`; the command line skips the
  line, and a text item skips that one study question. WikiBigEdit has rows whose subject is "What", "In" or "Who".
  2.1.0 learned them, and their neurons switched on at the start of every question beginning with that word: in the
  long stream, six such rows took the nearby facts it knew from 93.7% (5,000 facts) to 58.2% (13,000). Forgetting
  those six subjects brought it back to 90.6%. Of WikiBigEdit's 16,000 subjects, only those are refused.
- **`preserve=True`, off by default.** A subject's neurons switch on at its name, so a new fact reaches every
  question about that subject. Teaching a made-up code name to 200 subjects the model knew, its own known answer
  about the same subject stayed right 32.0% of the time in 2.1.0 and 25.0% in 2.1.1; with `preserve=True` ("Tell me
  about {subject}." and "What is {subject} known for?" must go on as the model answered them before) it stays right
  80.5%. It is off by default because on facts the model has wrong it also keeps the wrong belief: on the parity
  run, new wordings fall from 66.0% to 26.4%. Turn it on when you add facts about subjects the model already knows
  well. `preserve_weight` (16) sets the balance; both may be changed on any call.
- The calibration cache is written through a temporary file per writer, so processes that calibrate the same model
  at once cannot corrupt it.

## 2.1.0 (5 December 2026)

The first release on PyPI. Learning is one function on a plain transformers model.

- `sthiti.learn(model, tokenizer, item)`: one question and answer at a time, written into the model's own
  feed-forward weights. The model stays a transformers model: `generate`, `save_pretrained` and
  `AutoModelForCausalLM.from_pretrained` work as usual and keep the facts, and a reloaded model keeps learning,
  because what learning needs next is kept in `config.sthiti`.
- Items are dicts or JSON strings: `{"question", "answer"}` with an optional `"subject"`, or `{"text"}` to learn
  without an answer key.
- `sthiti.facts`, `sthiti.forget`, `sthiti.stats`. Moving facts to another model is replaying `sthiti.facts`.
- `sthiti learn MODEL --out DIR` reads JSON lines from a file or standard input, learns them one at a time, saves
  every 1,000 lines by swapping in a fully written folder, and resumes where it stopped. `sthiti ask`, `facts`,
  `forget`.
- At scale: the bookkeeping grows in place (buffers double, subjects are found through an index, a new fact updates
  only the thresholds it touches), and every layer is widened in steps rather than one fact at a time.
- Production details: one lock per model; value fitting retries with smaller batches on out-of-memory; learning
  leaves `requires_grad` as it found it; the calibration cache is keyed by the model's weights; sentence splitting
  keeps initials and abbreviations inside the sentence.
- Dense gated SiLU models (Llama, Qwen including Qwen3.5, Mistral and similar). Mixtures of experts and LFM2 are
  refused with a clear error.
- Removed from 2.0.0 (which was tagged on GitHub but never published): the `Sthiti` class, its memory files, neurons
  beside the layer, and `export`; the model itself is now the checkpoint.

## 2.0.0 (5 December 2026, GitHub only)

The first version of Sthiti v2: learning facts with or without an answer key, each subject written as two neurons in
one early feed-forward layer.
