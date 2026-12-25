"""Tests for matched model training."""
import unittest

import numpy as np

from aeris.config import BASELINE_CLASSES, CLASSES, MIN_CONFIDENCE, STARTER_CLASSES
from aeris.train import confidence_decision, earliest_takes, matched_take_folds, metrics, parse_class_selection, remap_labels, take_folds, vote_probabilities


def make_item(take_id, label):
    raw = np.tile(np.arange(20, dtype=np.float32)[:, None], (1, 53)) * (label + 1)
    return ("P01", take_id, label, np.zeros((1, 300, 53), dtype=np.float32), False, "roomA", raw)


class MatchedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.items = [make_item(label * 5 + take, label) for label in range(5) for take in range(5)]

    def test_matched_baseline_uses_first_three_takes_per_class(self):
        baseline = earliest_takes(self.items)
        self.assertEqual(len(baseline), 15)
        for label in range(5):
            ids = sorted(item[1] for item in baseline if item[2] == label)
            self.assertEqual(ids, [label * 5, label * 5 + 1, label * 5 + 2])

    def test_three_folds_hold_out_whole_takes_once(self):
        folds = list(take_folds(self.items))
        self.assertEqual(len(folds), 3)
        held_out = []
        test_sizes = []
        for train, test in folds:
            train_ids = {item[1] for item in train}
            test_ids = {item[1] for item in test}
            self.assertFalse(train_ids & test_ids)
            test_sizes.append(len(test))
            held_out.extend(test_ids)
        self.assertEqual(sorted(test_sizes), [5, 10, 10])
        self.assertEqual(sorted(held_out), sorted(item[1] for item in self.items))

    def test_matched_comparison_uses_same_held_out_original_takes(self):
        baseline = earliest_takes(self.items)
        old_folds = list(matched_take_folds(baseline, baseline))
        expanded_folds = list(matched_take_folds(self.items, baseline))
        self.assertEqual(
            [[item[1] for item in test] for _, test in old_folds],
            [[item[1] for item in test] for _, test in expanded_folds],
        )
        self.assertEqual([len(train) for train, _ in old_folds], [10, 10, 10])
        self.assertEqual([len(train) for train, _ in expanded_folds], [20, 20, 20])

    def test_sparse_original_class_ids_are_remapped_before_scoring(self):
        class_ids = np.array([CLASSES.index(label) for label in STARTER_CLASSES])
        remapped = remap_labels(class_ids, list(STARTER_CLASSES))
        self.assertEqual(remapped.tolist(), list(range(len(STARTER_CLASSES))))
        result = metrics(remapped, remapped, list(STARTER_CLASSES))
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_precision"], 1.0)

    def test_majority_vote_wins_and_soft_probabilities_break_three_way_tie(self):
        outputs = [
            np.array([[0.7, 0.2, 0.1], [0.6, 0.2, 0.2]]),
            np.array([[0.6, 0.3, 0.1], [0.1, 0.8, 0.1]]),
            np.array([[0.1, 0.8, 0.1], [0.05, 0.15, 0.8]]),
        ]
        majority = vote_probabilities(outputs)
        self.assertEqual(majority.argmax(axis=1).tolist(), [0, 1])
        single = vote_probabilities([output[0] for output in outputs])
        self.assertEqual(single.shape, (3,))
        self.assertAlmostEqual(float(single.sum()), 1.0)

    def test_low_confidence_abstains_to_quiet_but_keeps_high_confidence_movement(self):
        labels = list(STARTER_CLASSES)
        raw, shown, confidence, accepted = confidence_decision(
            np.array([0.05, 0.89, 0.02, 0.02, 0.02]), labels, min_confidence=0.90
        )
        self.assertEqual(labels[raw], "Person walking")
        self.assertEqual(labels[shown], "Quiet")
        self.assertFalse(accepted)
        self.assertAlmostEqual(confidence, 0.89)

        raw, shown, confidence, accepted = confidence_decision(
            np.array([0.02, 0.92, 0.02, 0.02, 0.02]), labels, min_confidence=0.90
        )
        self.assertEqual(labels[raw], "Person walking")
        self.assertEqual(labels[shown], "Person walking")
        self.assertTrue(accepted)
        self.assertAlmostEqual(confidence, 0.92)

    def test_class_selection_allows_quiet_and_walking_without_other_labels(self):
        self.assertEqual(parse_class_selection("Quiet, Person walking"), ("Quiet", "Person walking"))
        with self.assertRaisesRegex(ValueError, "include Quiet"):
            parse_class_selection("Person walking,Person clapping")
        with self.assertRaisesRegex(ValueError, "at least two"):
            parse_class_selection("Quiet")

    def test_default_baseline_includes_every_recorded_starter_class(self):
        self.assertEqual(
            parse_class_selection(",".join(BASELINE_CLASSES)),
            STARTER_CLASSES,
        )

    def test_live_without_confidence_gate_shows_top_class_at_any_score(self):
        labels = list(STARTER_CLASSES)
        self.assertEqual(MIN_CONFIDENCE, 0.0)
        probabilities = np.array([0.18, 0.17, 0.16, 0.25, 0.24])
        raw, shown, confidence, accepted = confidence_decision(probabilities, labels)
        self.assertEqual(labels[raw], "Person squatting")
        self.assertEqual(labels[shown], "Person squatting")
        self.assertTrue(accepted)
        self.assertEqual(confidence, 0.25)


if __name__ == "__main__":
    unittest.main()
