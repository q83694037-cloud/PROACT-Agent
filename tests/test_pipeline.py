"""Data isolation, resumable predictions, comparison and SFT settings without GPUs."""
import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from proact.data import prepare, scan
from proact.io import dump, jsonlines, read_json, write_json
from proact.prediction import compare, evaluate, parse_label, predict
from proact.training import fit_example, make_config


def fixture():
    rows = []
    for root, part in (("aa", "train"), ("bb", "train"), ("cc", "eval")):
        for lang in ("en", "zh"):
            for step, label in [(1, 0), (5, 1)]:
                target = {"label": label}
                if label:
                    target["reason"] = "hidden fixture reason"
                current = "Current Step to Evaluate: [User]" if step == 1 else "当前步骤评估：[Agent]"
                human = f"request {root} {lang}\n{current}"
                rows.append(dict(id=f"secret-{root}-{step}-{lang}", canonical_root_id=root,
                                 language=lang, source_dataset=part, step_number=step,
                                 split=part, assigned_split=part, original_split="train",
                                 label=label, conversations=[
                                    {"from": "system", "value": "judge"},
                                    {"from": "human", "value": human},
                                    {"from": "gpt", "value": dump(target)}]))
    return rows


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "raw.json"
        self.write(fixture())
        self.data = self.root / "data"
        self.inputs = self.data / "eval.inputs.jsonl"
        self.gold = self.data / "eval.gold.jsonl"

    def write(self, rows):
        self.path.write_text("[\n" + ",\n".join(map(dump, rows)) + "\n]\n", encoding="utf-8")

    def test_no_leakage(self):
        info = prepare(self.path, self.data, dev_roots=1)
        self.assertEqual(info["states"], {"train": 4, "dev": 4, "eval": 4})
        self.assertFalse(info["full_split"])
        train = list(jsonlines(self.data / "train.jsonl"))
        self.assertEqual(set(train[0]), {"system", "conversations"})
        self.assertEqual([m["from"] for m in train[0]["conversations"]], ["human", "gpt"])
        self.assertNotIn("request cc", dump(train))
        self.assertNotIn("hidden fixture reason", self.inputs.read_text())
        with self.assertRaises(FileExistsError):
            prepare(self.path, self.data)

    def test_reject_malformed_corpora(self):
        for action in ("duplicate", "wrong_label", "leak", "missing_pair", "unsafe_tail"):
            with self.subTest(action=action):
                rows = fixture()
                if action == "duplicate":
                    rows.append(rows[0])
                elif action == "wrong_label":
                    rows[1]["label"] = 0
                elif action == "leak":
                    rows[0]["split"] = rows[0]["assigned_split"] = "eval"
                elif action == "missing_pair":
                    rows.pop()
                else:
                    for i in (0, 2):
                        rows[i]["label"] = 1
                        rows[i]["conversations"][2] = copy.deepcopy(rows[1]["conversations"][2])
                self.write(rows)
                with self.assertRaises(ValueError):
                    scan(self.path)

    def test_strict_parser(self):
        self.assertEqual(parse_label(' {"label":1, "reason":"ok"} '), 1)
        self.assertEqual(parse_label('{"label":0}'), 0)
        for invalid in ('1', 'yes', '[]', '{"label":1} trailing', '{"label":true}',
                        '{"label":"0"}', '{"label":1, "label":0}', '{"label":1.0}',
                        '{"label":1, "reason":NaN}'):
            self.assertIsNone(parse_label(invalid))

    def test_interrupted_resume_and_comparison(self):
        prepare(self.path, self.data)
        baseline = self.root / "base"
        tuned = self.root / "tuned"
        model = Mock()
        model.generate.side_effect = [[{"text": '{"label":0}'}, {"text": "invalid"}], RuntimeError()]
        with self.assertRaises(RuntimeError):
            predict(self.inputs, baseline, lambda: model, {"m": "a"}, 2)
        self.assertNotIn("secret-", repr(model.generate.call_args_list))
        self.assertNotIn("hidden fixture reason", repr(model.generate.call_args_list))
        with self.assertRaises(ValueError):
            evaluate(self.gold, baseline)
        with (baseline / "predictions.jsonl").open("ab") as f:
            f.write(b'{"unfinished":')
        model.generate.side_effect = [[{"text": '{"label":0}'}, {"text": '{"label":0}'}]]
        predict(self.inputs, baseline, lambda: model, {"m": "a"}, 2)
        predict(self.inputs, baseline, lambda: self.fail("reloaded"), {"m": "a"}, 2)
        self.assertEqual(model.generate.call_count, 3)
        with self.assertRaises(ValueError):
            predict(self.inputs, baseline, lambda: model, {"m": "b"})
        result = evaluate(self.gold, baseline)
        self.assertEqual(result["overall"]["states"]["invalid"], 1)
        model.generate.side_effect = [[{"text": '{"label":0}'}, {"text": '{"label":1}'}] * 2]
        predict(self.inputs, tuned, lambda: model, {"m": "b"})
        baseline_metrics = baseline / "metrics.json"
        baseline_metrics.write_text('{"preserve": true}', encoding="utf-8")
        delta = compare(self.gold, baseline, tuned)
        self.assertEqual(read_json(baseline_metrics), {"preserve": True})
        self.assertEqual(delta["paired"]["fixed"], 2)
        self.assertEqual(delta["delta_percentage_points"]["exact_boundary"], 100)
        spec = read_json(tuned / "run.json")
        spec["settings"]["batch"] = 99
        write_json(tuned / "run.json", spec)
        with self.assertRaisesRegex(ValueError, "batch"):
            compare(self.gold, baseline, tuned)

    def test_training_recipe_and_truncation(self):
        cfg = make_config(self.root, self.root)
        self.assertFalse(cfg["train_on_prompt"])
        self.assertEqual(cfg["lora_rank"], 16)
        self.assertEqual(cfg["gradient_accumulation_steps"] * cfg["per_device_train_batch_size"], 32)
        row = {"system": "Judge", "conversations": [{"value": "TASK" + "x" * 300 + "FINAL"},
                                                   {"value": '{"label":1,"reason":"all"}'}]}
        tok = Mock()
        tok.encode.side_effect = lambda s, **kw: list(s)
        tok.decode.side_effect = lambda ts, **kw: "".join(ts)
        self.assertGreater(fit_example(row, tok, 200), 200)
        self.assertTrue(row["conversations"][0]["value"].startswith("TASK"))
        self.assertTrue(row["conversations"][0]["value"].endswith("FINAL"))
        self.assertLessEqual(fit_example(row, tok, 200), 200)
        self.assertIn("all", row["conversations"][1]["value"])
