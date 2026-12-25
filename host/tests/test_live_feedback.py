"""Tests for live prediction feedback."""
import time
import unittest

from live import Recorder


class RecorderFeedbackTests(unittest.TestCase):
    def test_counts_model_predictions_against_selected_recording_label(self):
        recorder = Recorder()
        recorder.file = object()
        recorder.started = time.monotonic() - 4
        recorder.label = "Person squatting"

        recorder.observe_prediction("Person squatting")
        recorder.observe_prediction("Person clapping")

        status = recorder.status()
        self.assertEqual(status["prediction_correct"], 1)
        self.assertEqual(status["prediction_total"], 2)
        self.assertEqual(status["prediction_accuracy"], 0.5)

    def test_ignores_predictions_before_a_full_labeled_window_is_recorded(self):
        recorder = Recorder()
        recorder.file = object()
        recorder.started = time.monotonic()
        recorder.label = "Person clapping"

        recorder.observe_prediction("Person clapping")

        self.assertEqual(recorder.status()["prediction_total"], 0)


if __name__ == "__main__":
    unittest.main()
