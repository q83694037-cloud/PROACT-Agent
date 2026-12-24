"""Offline checks of SFT targets, split isolation and cache integrity."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from proact.io import dump, fingerprint, jsonlines, read_json, write_json
from proact.sft_data import fit_example, prepare_sft


def example(answer, user="task"):
    return {"system": "judge", "conversations": [
        {"from": "human", "value": user}, {"from": "gpt", "value": answer}]}


class SFTDataTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.model = self.data / "model"
        self.model.mkdir()
        self.cache = self.data / "sft" / "dataset"
        self.source = self.data / "train.jsonl"
        self.allowed = example('{"label":0}')
        self.blocked = example(dump({"label": 1, "reason": "禁止", "nextToken": "extra"}),
                               "TASK" + "文" * 500 + "CURRENT")
        self.loader = Mock()
        self.tokenizer = self.loader.from_pretrained.return_value
        self.tokenizer.encode.side_effect = lambda text, **kw: list(text)
        self.tokenizer.decode.side_effect = lambda ids, **kw: "".join(ids)
        modules = patch.dict(sys.modules, transformers=Mock(AutoTokenizer=self.loader))
        modules.start()
        self.addCleanup(modules.stop)

    def write_train(self, *rows):
        self.source.write_text("".join(dump(r) + "\n" for r in rows), encoding="utf-8")
        # Listed holdouts are deliberately absent. Any attempt to read them must fail.
        write_json(self.data / "manifest.json", {
            "states": {"train": len(rows), "dev": 1, "eval": 2},
            "files": {"train.jsonl": fingerprint(self.source), "dev.inputs.jsonl": "unused",
                      "eval.inputs.jsonl": "unused", "eval.gold.jsonl": "unused"}})

    def prepare(self, cutoff=200):
        return prepare_sft(self.data, self.model, self.cache, cutoff)

    def test_train_only_preserves_targets_and_shortens_user(self):
        self.write_train(self.allowed, self.blocked)
        stats = self.prepare()
        self.assertEqual(stats["rows"], 2)
        for key in ("allowed", "blocked", "removed_next_token", "shortened"):
            self.assertEqual(stats[key], 1)
        self.assertEqual(list(jsonlines(self.source)), [self.allowed, self.blocked])
        allowed, blocked = jsonlines(self.cache / "train.jsonl")
        self.assertEqual(allowed, self.allowed)
        self.assertEqual(blocked["system"], "judge")
        human, target = blocked["conversations"]
        self.assertTrue(human["value"].startswith("TASK"))
        self.assertTrue(human["value"].endswith("CURRENT"))
        self.assertEqual(json.loads(target["value"]), {"label": 1, "reason": "禁止"})
        self.assertLessEqual(fit_example(blocked, self.tokenizer, 200), 200)
        info = read_json(self.cache / "dataset_info.json")
        self.assertEqual(list(info), ["proact"])
        self.assertEqual(info["proact"]["file_name"], "train.jsonl")

    def test_cache_reuse_and_integrity(self):
        self.write_train(self.allowed)
        self.assertEqual(self.prepare(), self.prepare())
        self.loader.from_pretrained.assert_called_once_with(str(self.model), local_files_only=True)
        with self.assertRaises(ValueError):
            self.prepare(cutoff=250)
        (self.cache / "train.jsonl").write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.prepare()

    def test_reject_changed_source_even_with_cache(self):
        self.write_train(self.allowed)
        self.prepare()
        self.source.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "modified"):
            self.prepare()

    def test_reject_invalid_targets_without_partial_cache(self):
        for target in ({"label": 0, "unknown": 1}, {"label": True}, {"label": 1},
                       {"label": 1, "reason": "x" * 500}):
            with self.subTest(keys=list(target)):
                self.write_train(self.allowed, example(dump(target)))
                with self.assertRaisesRegex(ValueError, "line 2"):
                    self.prepare()
                self.assertFalse(self.cache.exists())
