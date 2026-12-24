"""Construct a randomly initialized, CPU-sized Qwen2 fixture. No external downloads."""
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM


def make_tiny(path):
    path.mkdir(parents=True)
    tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    vocabulary = tokens + sorted(pre_tokenizers.ByteLevel.alphabet())
    byte_bpe = Tokenizer(models.BPE({word: i for i, word in enumerate(vocabulary)}, []))
    byte_bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    byte_bpe.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=byte_bpe,
                                  pad_token=tokens[0], eos_token=tokens[2],
                                  additional_special_tokens=tokens[1:], model_max_length=4096)
    tok.chat_template = (
        "{% for m in messages %}{{'<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n'}}"
        "{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\\n'}}{% endif %}"
    )
    tok.save_pretrained(path)
    torch.manual_seed(42)
    config = Qwen2Config(vocab_size=len(tok), num_hidden_layers=1, hidden_size=32,
                         intermediate_size=64, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=4096, bos_token_id=0, eos_token_id=2,
                         pad_token_id=0, tie_word_embeddings=False)
    Qwen2ForCausalLM(config).save_pretrained(path)


if __name__ == "__main__":
    make_tiny(Path(sys.argv[1]))
