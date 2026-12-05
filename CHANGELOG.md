# Changelog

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
