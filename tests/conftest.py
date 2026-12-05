"""Tiny models and a word-level tokenizer built in memory, so the tests need no download and no GPU."""

from __future__ import annotations

import pytest
import torch

SPECIAL = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>"]
WORDS = """
system user assistant answer with only the a single word name or number no explanation briefly question information
where was born who wrote what is capital of which city from in did play for team write novel book river country
lotte tarraen vienna mirela okafor salt roads lagos piet van daalen utrecht ines morrow kestrel bay harbour lisbon
quill marsh tomas reyes ostrava north sea it has been many years and people there live by fishing farming trade
music art old new town large small every day week month this that those these then when how why because some
here piece different short questions answers each must thing about put on its own line as example for birthplace
""".split()
PUNCT = list(".,:;?!'\"|-()") + [str(i) for i in range(10)]
TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")

FILLER = [
    "the old town has many people and they live by fishing and trade",
    "every week the river city has music and art for people from the north",
    "this small country has a large harbour and the capital is by the sea",
    "people there play music every day and many live by farming",
    "the new team did play in the old city of utrecht this month",
    "many years ago the town was small and the river was large",
    "the book is about a city by the sea and the people who live there",
    "a short novel about trade and fishing in a small harbour town",
    "some people wrote about the north sea and the old river",
    "how the capital of the country has been a city of trade",
    "lisbon and vienna have music and art and many people",
    "the harbour of lagos is large and people live by trade",
]


def make_tokenizer():
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {}
    for w in SPECIAL + WORDS + PUNCT:
        vocab.setdefault(w, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.normalizer = normalizers.Lowercase()
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>",
                                  additional_special_tokens=["<|im_start|>"])
    tok.chat_template = TEMPLATE
    return tok


def negatives(tok):
    from sthiti.model import SYSTEM, chat

    qs = ["Where was Ines Morrow born?", "Who wrote Kestrel Bay?", "What is the capital of Ostrava?",
          "Which team did Tomas Reyes play for?", "Where was Piet van Daalen born?", "Who wrote Quill Marsh?"]
    return FILLER * 3 + [chat(tok, q, SYSTEM) for q in qs]


ARCHS = {
    "llama": ("LlamaConfig", "LlamaForCausalLM", {}),
    "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", {}),
    "mixtral": ("MixtralConfig", "MixtralForCausalLM", {"num_local_experts": 4, "num_experts_per_tok": 2}),
    "qwen2_moe": ("Qwen2MoeConfig", "Qwen2MoeForCausalLM", {"num_experts": 4, "num_experts_per_tok": 2,
                                                             "moe_intermediate_size": 32,
                                                             "shared_expert_intermediate_size": 32}),
    "lfm2": ("Lfm2Config", "Lfm2ForCausalLM", {"block_ff_dim": 64, "block_auto_adjust_ff_dim": False}),
    "qwen3_5": ("Qwen3_5TextConfig", "Qwen3_5ForCausalLM", {
        "head_dim": 8, "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"]}),
}


def tiny(tok, arch: str = "llama", hidden: int = 32, layers: int = 4, seed: int = 0):
    import transformers

    cfg_name, model_name, extra = ARCHS[arch]
    if not hasattr(transformers, cfg_name):
        pytest.skip("%s is not in this transformers" % cfg_name)
    torch.manual_seed(seed)
    cfg = getattr(transformers, cfg_name)(
        vocab_size=len(tok), hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id, bos_token_id=None, tie_word_embeddings=False, initializer_range=0.25,
        **extra)
    model = getattr(transformers, model_name)(cfg).eval()
    with torch.no_grad():   # a large constant direction in the residual, as real language models have
        model.get_input_embeddings().weight[:, 0] = 8.0
    model.generation_config.pad_token_id = tok.pad_token_id
    model.generation_config.eos_token_id = tok.eos_token_id
    return model


@pytest.fixture(scope="session")
def tok():
    return make_tokenizer()


@pytest.fixture
def make(tok, tmp_path):
    from sthiti import Sthiti

    def _make(arch="llama", hidden=32, seed=0, **kw):
        kw.setdefault("steps", 40)
        return Sthiti(tiny(tok, arch, hidden, seed=seed), tok, negatives=negatives(tok), verbose=False,
                      cache_dir=str(tmp_path / "cache"), **kw)
    return _make
