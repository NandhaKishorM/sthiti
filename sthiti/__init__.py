"""Sthiti: a language model that keeps learning, one fact at a time, by writing each new fact into two new neurons.

    from sthiti import Sthiti

    s = Sthiti("Qwen/Qwen3.5-0.8B")
    s.learn("Where was Lotte Tarraen born?", "Vienna", subject="Lotte Tarraen")   # with an answer key
    s.read("Mirela Okafor wrote the novel Salt Roads.")                          # without one
    s.ask("Who wrote Salt Roads?")
    s.save("memory.sthiti")
"""

from .core import Learned, Sthiti
from .memory import Bank, Calibration, Memory

__version__ = "2.0.0"

__all__ = ["Sthiti", "Learned", "Bank", "Calibration", "Memory", "__version__"]
