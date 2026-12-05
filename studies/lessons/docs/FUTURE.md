# Future work

In order of value. Contributions are welcome on any of these; see CONTRIBUTING.md.

1. **A true weight change.** A lesson has the shape of one extra feed-forward neuron: an input direction, a gated
   activation, an output direction. Writing lessons into the weights as neurons, rather than applying them at each
   option's last token, would make Sthiti work for any kind of answer, not only multiple choice. First test: the
   missing-part, subject-gated lesson at every token (`--where all`); the earlier, simpler push was weaker there.
2. **Learning that does not stop.** Within one subject Sthiti stops at its learner's level. Add subjects round
   after round and show the total keeps rising while every earlier subject holds.
3. **Raising its own ceiling.** Fit the learner twice on the same questions, on the original model's states and on
   the states with lessons. If the second learner is clearly better, each round makes the next one possible: the
   first sign of learning that speeds itself up.
4. **A stronger learner.** More layers and a larger resolution as the data grows, to raise the ceiling the model
   climbs toward.
5. **Head to head.** Against the closest published methods (probe-gated steering, self-editing with a held-out
   check) on the same model and data, and on a second model.
6. **Real decisions.** Pick-one-option decisions in production, for weeks: keeps learning, never hurts another
   subject, every lesson listed and removable.
7. **A public record for every lesson**: what it fixed, what it broke, where it applies, and a one-step undo.
