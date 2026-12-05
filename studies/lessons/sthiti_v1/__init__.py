"""Sthiti: a frozen language model keeps learning from checked results, with no gradient descent.

`Probe` (closed-form linear probes over hidden states), `OptionJudge` (options judged right or wrong, correcting the
model's answer), `Lessons` and `lever` (writing what was learned into the model's forward pass), and `sthiti_v1.run`
(the round-by-round loop with its check).
"""

from .judge import OptionJudge, sign_test
from .probe import Probe

__all__ = ["OptionJudge", "Probe", "sign_test"]
__version__ = "0.1.0"
