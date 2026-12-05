"""Sthiti: a language model keeps learning, one question and answer at a time, written into its own weights.

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import sthiti

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")

    sthiti.learn(model, tokenizer, {"question": "Where was Lotte Tarraen born?", "answer": "Vienna"})

    model.save_pretrained("qwen-with-facts")      # loads again with AutoModelForCausalLM, facts included
"""

from .core import Learned, facts, forget, learn, stats

__version__ = "2.1.1"

__all__ = ["learn", "facts", "forget", "stats", "Learned", "__version__"]
