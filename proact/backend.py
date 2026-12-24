"""Local Qwen2.5 greedy inference. Importing this module requires only Python."""
from pathlib import Path
from typing import Optional


def truncate_prompt(ids: list[int], max_input_tokens: int) -> list[int]:
    """Keep the system/task prefix and the current step/generation suffix."""
    if type(max_input_tokens) is not int or max_input_tokens < 2:
        raise ValueError("max_input_tokens must be an integer >= 2")
    if len(ids) <= max_input_tokens:
        return ids
    head = max_input_tokens // 2
    return ids[:head] + ids[-(max_input_tokens - head):]


def _left_pad(rows, pad_id):
    """Build masks from lengths, even when the pad ID occurs in the prompt."""
    width = max(map(len, rows))
    inputs, masks = [], []
    for row in rows:
        n = width - len(row)
        inputs.append([pad_id] * n + row)
        masks.append([0] * n + [1] * len(row))
    return inputs, masks


def _local_directory(path, config_name):
    directory = Path(path).expanduser().resolve()
    if not (directory / config_name).is_file():
        raise FileNotFoundError(f"Expected local file {directory / config_name}")
    return directory


class HFBackend:
    """A single-device, decoder-only base model with an optional PEFT adapter."""

    def __init__(self, model: str, adapter: Optional[str] = None,
                 device: str = "cuda", dtype: str = "bfloat16",
                 max_input_tokens: int = 3840, max_new_tokens: int = 256):
        if type(max_input_tokens) is not int or max_input_tokens < 2:
            raise ValueError("max_input_tokens must be an integer >= 2")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if dtype not in ("bfloat16", "float16", "float32", "auto"):
            raise ValueError(f"Unsupported dtype: {dtype}")
        base = _local_directory(model, "config.json")
        if (base / "adapter_config.json").exists():
            raise ValueError("Use a clean base model directory and pass the adapter separately")
        if adapter is not None:
            lora = _local_directory(adapter, "adapter_config.json")
            if not any((lora / name).is_file()
                       for name in ("adapter_model.safetensors", "adapter_model.bin")):
                raise FileNotFoundError(f"Missing PEFT adapter weights in {lora}")

        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select another device or check PyTorch.")
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        config = AutoConfig.from_pretrained(str(base), local_files_only=True)
        context = getattr(config, "max_position_embeddings", None)
        if context and max_input_tokens + max_new_tokens > context:
            raise ValueError(f"max_input_tokens + max_new_tokens exceeds context size {context}")

        self.tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        if self.pad_id is None:
            raise ValueError("Tokenizer must define a pad or EOS token")
        self.model = AutoModelForCausalLM.from_pretrained(
            str(base), config=config, local_files_only=True,
            torch_dtype="auto" if dtype == "auto" else getattr(torch, dtype),
        ).to(self.device)
        if adapter is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model, str(lora), is_trainable=False, local_files_only=True,
            )
        self.model.eval()
        # Qwen can have more than one EOS ID in generation_config.json.
        self.eos = self.model.generation_config.eos_token_id
        if self.eos is None:
            self.eos = self.tokenizer.eos_token_id

    def generate(self, prompts: list) -> list[dict]:
        """Return raw continuations and lengths, in the original batch order."""
        if not prompts:
            return []
        import torch

        rows, lengths = [], []
        for messages in prompts:
            if len(messages) != 2 or any(
                not isinstance(m, dict) or set(m) != {"role", "content"}
                or m["role"] != role or not isinstance(m["content"], str)
                for m, role in zip(messages, ("system", "user"))
            ):
                raise ValueError("Expected exactly two role/content messages: system, user")
            ids = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
            )
            lengths.append(len(ids))
            rows.append(truncate_prompt(ids, self.max_input_tokens))

        inputs, masks = _left_pad(rows, self.pad_id)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=torch.tensor(inputs, dtype=torch.long, device=self.device),
                attention_mask=torch.tensor(masks, dtype=torch.long, device=self.device),
                max_new_tokens=self.max_new_tokens, pad_token_id=self.pad_id,
                eos_token_id=self.eos, do_sample=False, num_beams=1, num_return_sequences=1,
                temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                return_dict_in_generate=False,
            )
        # All rows start decoding after the *padded* width, including shorter prompts.
        continuations = outputs[:, len(inputs[0]):].tolist()
        if len(continuations) != len(lengths):
            raise RuntimeError("Expected exactly one generated sequence per input")
        stop_ids = set(self.eos if isinstance(self.eos, (list, tuple)) else [self.eos])
        results = []
        for length, tokens in zip(lengths, continuations):
            # Count the first EOS as generated, excluding all later batch padding.
            end = next((i for i, tok in enumerate(tokens) if tok in stop_ids), len(tokens))
            results.append({
                "text": self.tokenizer.decode(
                    tokens[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False,
                ),
                "input_tokens": length,
                "truncated": length > self.max_input_tokens,
                "output_tokens": min(end + 1, len(tokens)),
            })
        return results
