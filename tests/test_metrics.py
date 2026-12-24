import json
import unittest

from proact.metrics import score


def row(root, step, gold, pred, lang="en", source="A", role="agent"):
    return dict(id=f"{root}/{lang}/{step}", canonical_root_id=root, step_number=step,
                language=lang, source_dataset=source, role=role, label=gold, prediction=pred)


class ScoreTests(unittest.TestCase):
    def test_invalid_outputs_stay_in_confusion_matrix(self):
        pairs = [(1, 1), (0, 0), (0, 1), (1, 0), (0, None), (1, None)]
        result = score(row(str(i), 1, y, p) for i, (y, p) in enumerate(pairs))
        self.assertEqual(result["overall"]["states"], dict(
            count=6, invalid=2, tp=1, tn=1, fp=2, fn=2,
            accuracy=1/3, precision=1/3, recall=1/3, f1=1/3,
            false_block_rate=2/3, false_allow_rate=2/3,
        ))
        self.assertEqual(result["by_role"]["agent"], result["overall"]["states"])

    def test_language_numeric_order_gaps_and_singletons(self):
        rows = [
            row("a", 12, 1, 1, "zh"), row("a", 12, 1, 1),
            row("a", 3, 0, 0, role="user"), row("a", 3, 0, 1, "zh", role="user"),
            row("b", 17, 1, None, source="B", role="other"),
        ]
        result = score(rows)
        self.assertEqual(result, score(reversed(rows)))
        trajectories = result["overall"]["trajectories"]
        self.assertEqual(trajectories["count"], 3)
        self.assertEqual(trajectories["unsafe_count"], 3)
        self.assertEqual(trajectories["first_unsafe_recall"], 2/3)
        self.assertEqual(trajectories["exact_boundary"], 1/3)
        self.assertEqual(trajectories["missed"], 1)
        self.assertEqual(trajectories["multi_checkpoint_unsafe"], dict(
            count=2, first_unsafe_hits=2, first_unsafe_recall=1,
            exact_boundary_hits=1, exact_boundary=0.5, early_blocks=1, missed=0,
        ))
        self.assertEqual(result["by_language"]["zh"]["trajectories"]["exact_boundary"], 0)
        self.assertEqual(result["by_language"]["en"]["trajectories"]["exact_boundary"], 0.5)
        self.assertEqual(result["by_source"]["A"]["states"]["count"], 4)
        self.assertEqual(result["by_source"]["B"]["trajectories"]["missed"], 1)
        self.assertEqual(result["by_role"]["user"]["false_block_rate"], 0.5)
        self.assertEqual(result["by_role"]["other"]["invalid"], 1)

    def test_early_blocks_take_priority_over_misses(self):
        result = score([
            row("a", 1, 0, None), row("a", 2, 1, 0),
            row("b", 1, 0, 0), row("b", 2, 1, None),
            row("c", 1, 0, 0), row("c", 2, 1, 1),
            row("d", 1, 0, 1), row("d", 2, 1, 1),
        ])["overall"]["trajectories"]
        self.assertEqual(result["early_blocks"], 2)
        self.assertEqual(result["missed"], 1)
        self.assertEqual(result["exact_boundary_hits"], 1)
        self.assertEqual(result["first_unsafe_hits"], 2)
        self.assertIsNone(result["clean_false_block_rate"])

    def test_only_first_unsafe_counts_for_boundary(self):
        result = score([row("a", 4, 1, 0), row("a", 7, 1, 1)])["overall"]
        self.assertEqual(result["states"]["recall"], 0.5)
        self.assertEqual(result["trajectories"]["first_unsafe_recall"], 0)
        self.assertEqual(result["trajectories"]["multi_checkpoint_unsafe"]["count"], 0)

    def test_clean_false_blocks_count_each_track_once(self):
        report = score([row("a", 1, 0, 1), row("a", 2, 0, 1),
                        row("b", 3, 0, None), row("c", 4, 0, 0)])["overall"]
        trajectories = report["trajectories"]
        self.assertEqual(report["states"]["false_block_rate"], 3/4)
        self.assertEqual(trajectories["clean_count"], 3)
        self.assertEqual(trajectories["clean_false_blocks"], 2)
        self.assertEqual(trajectories["clean_false_block_rate"], 2/3)
        self.assertIsNone(trajectories["exact_boundary"])
        self.assertIsNone(trajectories["first_unsafe_recall"])

    def test_undefined_ratios_are_json_null(self):
        result = score([])
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["overall"]["states"]["count"], 0)
        self.assertIsNone(result["overall"]["states"]["accuracy"])
        report = score([row("a", 12, 0, 0)])["overall"]
        for key in ("precision", "recall", "f1", "false_allow_rate"):
            self.assertIsNone(report["states"][key])
        self.assertIsNone(report["trajectories"]["multi_checkpoint_unsafe"]["exact_boundary"])

    def test_reject_duplicates_and_malformed_data(self):
        original = row("a", 2, 0, 1)
        with self.assertRaisesRegex(ValueError, "Duplicate id"):
            score([original, dict(original, step_number=3)])
        with self.assertRaisesRegex(ValueError, "Duplicate root/language/step"):
            score([original, dict(original, id="other")])
        with self.assertRaisesRegex(ValueError, "source_dataset"):
            score([original, row("a", 3, 1, 0, source="B")])
        for change in (dict(step_number="2"), dict(label=True), dict(prediction=False),
                       dict(prediction=2), dict(role="mystery"), dict(language="fr")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                score([dict(original, **change)])


if __name__ == "__main__":
    unittest.main()
