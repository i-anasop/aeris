"""Tests for the local training lab."""
import os
import tempfile
import time
import unittest

import numpy as np
import torch

from aeris.config import BASELINE_CLASSES, CLASSES
from aeris.lab import NeuralLab, _augment, _take_split
from aeris.models import CNN1D
from live import Classifier


def take(person, take_id, label):
    rng = np.random.default_rng(take_id)
    raw = rng.normal(30, 0.5, size=(300, 53)).astype(np.float32)
    if label:
        raw += (np.sin(np.linspace(0, 12, 300) + label)[:, None] * 0.2).astype(np.float32)
    return (person, take_id, label, np.zeros((0, 300, 53), dtype=np.float32), False, "roomA", raw)


class NeuralLabTests(unittest.TestCase):
    def test_splits_source_takes_before_windowing(self):
        items = []
        for label, name in enumerate(BASELINE_CLASSES):
            items.extend(take("P01", label * 10 + index, CLASSES.index(name)) for index in range(3))
        training, validation, test, floors = _take_split(items)
        train_ids = {item[1] for item in training}
        validation_ids = {item[1] for item in validation}
        test_ids = {item[1] for item in test}
        repeated = _take_split(items)
        self.assertFalse(train_ids & validation_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(validation_ids & test_ids)
        self.assertEqual(len(training), len(validation))
        self.assertEqual(len(validation), len(test))
        self.assertEqual(train_ids, {item[1] for item in repeated[0]})
        self.assertEqual(validation_ids, {item[1] for item in repeated[1]})
        self.assertEqual(test_ids, {item[1] for item in repeated[2]})
        self.assertIn("roomA", floors)

    def test_augmentation_is_repeatable_and_keeps_source_window_count(self):
        windows = np.ones((3, 300, 53), dtype=np.float32)
        first = _augment(windows, seed=7)
        second = _augment(windows, seed=7)
        self.assertEqual(first.shape, (9, 300, 53))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[:3], windows)

    def test_shared_cnn_returns_logits_and_layer_activations(self):
        cnn = CNN1D(53, len(BASELINE_CLASSES))
        logits, activations = cnn(torch.zeros((2, 150, 53)), trace=True)
        self.assertEqual(tuple(logits.shape), (2, len(BASELINE_CLASSES)))
        self.assertEqual(activations["Conv 1 · 64 filters"].shape[1], 64)
        self.assertEqual(activations["Conv 2 · 128 filters"].shape[1], 128)

    def test_lab_exposes_only_the_recorded_csi_cnn(self):
        status = NeuralLab._empty_status()
        self.assertEqual(status["models"], ["cnn1d"])
        self.assertEqual(list(status["history"]), ["cnn1d"])

    def test_classifier_reloads_atomically_replaced_shared_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = os.path.join(directory, "shared_cnn1d.pt")
            metadata = {"model": "cnn1d", "gstd": 1.0, "classes": list(BASELINE_CLASSES)}
            first = CNN1D(53, len(BASELINE_CLASSES))
            for parameter in first.parameters():
                torch.nn.init.zeros_(parameter)
            torch.save({"metadata": metadata, "state_dict": first.state_dict()}, checkpoint_path)
            classifier = Classifier(checkpoint_path)
            original_mtime = classifier.checkpoint_mtime

            updated = CNN1D(53, len(BASELINE_CLASSES))
            for parameter in updated.parameters():
                torch.nn.init.zeros_(parameter)
            updated.h[1].bias.data[1] = 4.0
            temporary_path = checkpoint_path + ".tmp"
            torch.save({"metadata": metadata, "state_dict": updated.state_dict()}, temporary_path)
            os.replace(temporary_path, checkpoint_path)
            os.utime(checkpoint_path, (time.time() + 2, time.time() + 2))

            probabilities = classifier.proba(np.zeros((300, 53), dtype=np.float32))
            self.assertNotEqual(classifier.checkpoint_mtime, original_mtime)
            self.assertGreater(probabilities[1], probabilities[0])

    def test_lab_rejects_out_of_range_training_controls(self):
        lab = NeuralLab("unused")
        with self.assertRaisesRegex(ValueError, "Epochs"):
            lab.start(0, 0.001)
        with self.assertRaisesRegex(ValueError, "Learning rate"):
            lab.start(1, 0.1)

    def test_replay_can_select_a_held_out_class_and_returns_real_activations(self):
        lab = NeuralLab("unused")
        lab.models["cnn1d"] = CNN1D(53, len(BASELINE_CLASSES))
        lab.test_scalers["cnn1d"] = 1.0
        lab.test_data = (
            np.ones((2, 300, 53), dtype=np.float32),
            np.array([0, BASELINE_CLASSES.index("Person walking")], dtype=np.int64),
        )
        sample = lab.sample("cnn1d", "Person walking")
        self.assertEqual(sample["true_label"], "Person walking")
        self.assertEqual(len(sample["activations"]["Input · 53 CSI channels"]), 53)
        self.assertEqual(len(sample["activations"]["Output · class probabilities"]), len(BASELINE_CLASSES))

    def test_replay_rejects_unrecorded_classes(self):
        with self.assertRaisesRegex(ValueError, "recorded movement classes"):
            NeuralLab("unused").sample("cnn1d", "Person running")

    def test_replay_rejects_removed_mlp_option(self):
        with self.assertRaisesRegex(ValueError, "uses the 1D-CNN"):
            NeuralLab("unused").sample("mlp")


if __name__ == "__main__":
    unittest.main()
