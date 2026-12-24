"""Exercise the HF boundary offline without installing model dependencies."""
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

from proact.backend import HFBackend, truncate_prompt


def prompt(text):
    return [{"role": "system", "content": "judge"}, {"role": "user", "content": text}]


class BackendTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        (self.base / "config.json").write_text("{}")
        self.adapter = self.base / "adapter"
        self.adapter.mkdir()
        (self.adapter / "adapter_config.json").write_text('{"peft_type":"LORA"}')
        self.torch = SimpleNamespace(
            device=lambda name: SimpleNamespace(type=name),
            cuda=SimpleNamespace(is_available=lambda: True),
            tensor=lambda data, **kwargs: data, long=int, bfloat16="bf16",
            inference_mode=nullcontext,
        )
        self.hf = SimpleNamespace(AutoConfig=Mock(), AutoTokenizer=Mock(),
                                  AutoModelForCausalLM=Mock())
        self.hf.AutoConfig.from_pretrained.return_value.max_position_embeddings = 4096
        self.tok = self.hf.AutoTokenizer.from_pretrained.return_value
        self.tok.pad_token_id, self.tok.eos_token_id = 0, 99
        self.tok.decode.side_effect = lambda ids, **kwargs: " ".join(map(str, ids))
        self.model = self.hf.AutoModelForCausalLM.from_pretrained.return_value.to.return_value
        self.model.generation_config.eos_token_id = [98, 99]
        self.peft = SimpleNamespace(PeftModel=Mock())
        modules = patch.dict(sys.modules, torch=self.torch, transformers=self.hf, peft=self.peft)
        modules.start()
        self.addCleanup(modules.stop)

    def simulate_generation(self, model, suffixes):
        # A causal LM returns the padded input and the generated suffix together.
        def generate(input_ids, **kwargs):
            data = [row + tail for row, tail in zip(input_ids, suffixes)]
            tensor = MagicMock()
            tensor.__getitem__.side_effect = lambda key: SimpleNamespace(
                tolist=lambda: [row[key[1]] for row in data[key[0]]],
            )
            return tensor
        model.generate.side_effect = generate

    def test_truncate_head_and_tail(self):
        ids = list(range(8))
        self.assertEqual(truncate_prompt(ids, 8), ids)
        self.assertEqual(truncate_prompt(ids, 5), [0, 1, 5, 6, 7])
        self.assertEqual(truncate_prompt(ids, 2), [0, 7])
        with self.assertRaises(ValueError):
            truncate_prompt(ids, 1)

    def test_greedy_mixed_batch(self):
        backend = HFBackend(str(self.base), max_input_tokens=6, max_new_tokens=4)
        self.tok.apply_chat_template.side_effect = [[1, 0, 3], list(range(1, 10))]
        self.simulate_generation(self.model, [[7, 98, 0, 0], [11, 12, 13, 14]])
        prompts = [prompt("短"), prompt("longer")]
        self.assertEqual(backend.generate(prompts), [
            dict(text="7", input_tokens=3, truncated=False, output_tokens=2),
            dict(text="11 12 13 14", input_tokens=9, truncated=True, output_tokens=4),
        ])
        self.assertEqual(self.tok.apply_chat_template.call_args_list, [
            call(messages, tokenize=True, add_generation_prompt=True) for messages in prompts
        ])
        kwargs = self.model.generate.call_args.kwargs
        self.assertEqual(kwargs["input_ids"], [[0, 0, 0, 1, 0, 3], [1, 2, 3, 7, 8, 9]])
        self.assertEqual(kwargs["attention_mask"], [[0, 0, 0, 1, 1, 1], [1] * 6])
        self.assertEqual(kwargs["eos_token_id"], [98, 99])
        self.assertEqual(kwargs["max_new_tokens"], 4)
        self.assertFalse(kwargs["do_sample"])
        self.assertEqual(kwargs["num_beams"], 1)
        self.assertEqual(self.tok.padding_side, "left")
        self.model.eval.assert_called_once_with()
        self.peft.PeftModel.from_pretrained.assert_not_called()
        for factory in (self.hf.AutoConfig, self.hf.AutoTokenizer, self.hf.AutoModelForCausalLM):
            self.assertTrue(factory.from_pretrained.call_args.kwargs["local_files_only"])

    def test_adapter_generation_with_shared_eos_and_padding(self):
        (self.adapter / "adapter_model.safetensors").touch()
        self.tok.pad_token_id = None
        self.tok.apply_chat_template.return_value = [1, 99, 3]
        adapted = self.peft.PeftModel.from_pretrained.return_value
        adapted.generation_config.eos_token_id = None
        self.simulate_generation(adapted, [[99, 99, 99], [7, 8, 99]])
        backend = HFBackend(str(self.base), str(self.adapter), device="cpu", dtype="auto")
        self.peft.PeftModel.from_pretrained.assert_called_once_with(
            self.model, str(self.adapter), is_trainable=False, local_files_only=True,
        )
        adapted.eval.assert_called_once_with()
        self.assertEqual(backend.generate([prompt("a"), prompt("b")]), [
            dict(text="", input_tokens=3, truncated=False, output_tokens=1),
            dict(text="7 8", input_tokens=3, truncated=False, output_tokens=3),
        ])
        self.assertEqual(adapted.generate.call_args.kwargs["pad_token_id"], 99)
        self.model.generate.assert_not_called()

    def test_missing_sequence_does_not_silently_drop_a_row(self):
        self.tok.apply_chat_template.return_value = [1, 2]
        self.simulate_generation(self.model, [[7, 99]])
        with self.assertRaisesRegex(RuntimeError, "one generated sequence"):
            HFBackend(str(self.base)).generate([prompt("a"), prompt("b")])

    def test_empty_and_invalid_prompts(self):
        backend = HFBackend(str(self.base))
        self.assertEqual(backend.generate([]), [])
        for bad in (prompt("x") + [{"role": "assistant", "content": "answer"}],
                    prompt("x")[::-1], [prompt("x")[0], dict(prompt("x")[1], label=1)]):
            with self.assertRaises(ValueError):
                backend.generate([bad])
        self.tok.apply_chat_template.assert_not_called()
        self.model.generate.assert_not_called()

    def test_fail_before_loading_weights(self):
        for kwargs in (dict(max_input_tokens=1), dict(max_new_tokens=0),
                       dict(max_input_tokens=3841), dict(dtype="int8")):
            with self.assertRaises(ValueError):
                HFBackend(str(self.base), **kwargs)
        with self.assertRaises(FileNotFoundError):
            HFBackend(str(self.base / "missing"))
        with self.assertRaises(FileNotFoundError):
            HFBackend(str(self.base), str(self.adapter))
        (self.base / "adapter_config.json").touch()
        with self.assertRaises(ValueError):
            HFBackend(str(self.base))
        self.hf.AutoModelForCausalLM.from_pretrained.assert_not_called()
