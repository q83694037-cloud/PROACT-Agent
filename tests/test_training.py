"""Exercise the offline training safeguards without installing a GPU runtime."""
import fcntl
import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from proact.io import fingerprint, write_json
from proact.training import check_completed, latest_checkpoint, make_config, train


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        write_json(self.model / "config.json", {"max_position_embeddings": 4096})
        self.out = self.root / "output"
        self.adapter = self.out / "adapter"
        self.adapter.mkdir(parents=True)

    def test_recipe_overrides_and_limits(self):
        cfg = make_config(self.model, self.out, rank=8, alpha=16, dropout=0,
                          batch=1, accumulation=32, steps=1)
        self.assertEqual((cfg["lora_rank"], cfg["lora_alpha"], cfg["lora_dropout"]), (8, 16, 0))
        self.assertEqual(cfg["warmup_ratio"], 0)
        self.assertFalse(cfg["save_only_model"])
        for kw in ({"rank": 0}, {"alpha": -1}, {"dropout": 1}, {"lr": float("nan")},
                   {"device": "cpu"}, {"epochs": float("inf")}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                make_config(self.model, self.out, **kw)

    def test_latest_complete_checkpoint(self):
        self.assertIsNone(latest_checkpoint(self.adapter))
        previous, newest = [self.adapter / f"checkpoint-{n}" for n in (9, 10)]
        for n, folder in ((9, previous), (10, newest)):
            folder.mkdir()
            write_json(folder / "trainer_state.json", {"global_step": n})
            write_json(folder / "adapter_config.json", {"peft_type": "LORA"})
            for file in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                with zipfile.ZipFile(folder / file, "w") as z:
                    z.writestr("data", b"fixture")
        fake = MagicMock(SafetensorError=ValueError)
        fake.safe_open.return_value.__enter__.return_value.keys.return_value = ["layer.lora_B.weight"]
        with patch.dict(sys.modules, safetensors=fake):
            self.assertEqual(latest_checkpoint(self.adapter), newest)
            (newest / "optimizer.pt").write_bytes(b"partial")
            self.assertEqual(latest_checkpoint(self.adapter), previous)
            write_json(previous / "trainer_state.json", {"global_step": 8})
            with self.assertRaisesRegex(ValueError, "No complete"):
                latest_checkpoint(self.adapter)

    def test_completion_requires_both_files_unchanged(self):
        weights = self.adapter / "adapter_model.safetensors"
        config = self.adapter / "adapter_config.json"
        weights.write_bytes(b"adapter")
        write_json(config, {"r": 16})
        with self.assertRaisesRegex(ValueError, "not completed"):
            check_completed(self.adapter)
        write_json(self.out / "complete.json", dict(updated=True, sha256=fingerprint(weights),
                                                  config_sha256=fingerprint(config)))
        self.assertTrue(check_completed(self.adapter)["updated"])
        write_json(config, {"r": 8})
        with self.assertRaisesRegex(ValueError, "changed"):
            check_completed(self.adapter)
        write_json(config, {"r": 16})
        weights.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "changed"):
            check_completed(self.adapter)

    def test_preflight_does_not_start_training_or_fix_batch_size(self):
        out = self.root / "check"
        stats = dict(rows=2, sha256="converted", source=dict(train_sha256="raw", base_files=[]))
        with patch("proact.training.prepare_sft", return_value=stats), \
                patch("proact.training.verify_supervision", return_value={"verified": 2}), \
                patch("proact.training._check_device", side_effect=AssertionError):
            for batch in (1, 2):
                result = train(self.root, self.model, out, prepare_only=True, batch=batch)
                self.assertEqual(result["config"]["per_device_train_batch_size"], batch)
                self.assertEqual(result["supervision"]["verified"], 2)
            self.assertFalse((out / "training.json").exists())
            self.assertFalse((out / "adapter").exists())
            with self.assertRaisesRegex(ValueError, "without matching"):
                train(self.root, self.model, self.out)
            write_json(out / "training.json", {"train_sha256": "other"})
            with self.assertRaisesRegex(ValueError, "different settings"):
                train(self.root, self.model, out)

    def test_lock_and_context_size(self):
        with (self.out / ".sft.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "Another SFT"):
                train(self.root, self.model, self.out)
        with self.assertRaisesRegex(ValueError, "context length"):
            train(self.root, self.model, self.out, cutoff=8192)
