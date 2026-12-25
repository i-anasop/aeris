"""Tests that the shipped model matches what the dashboard expects."""
import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import live
from aeris.config import STARTER_CLASSES


class ShippedModelTest(unittest.TestCase):
    def test_labels_match_the_names_the_dashboard_understands(self):
        model = live.Classifier(live.V2_PATH)
        self.assertEqual(model.meta["classes"], list(STARTER_CLASSES))
        self.assertEqual(model.meta["model"], "cnn1d")


if __name__ == "__main__":
    unittest.main()
