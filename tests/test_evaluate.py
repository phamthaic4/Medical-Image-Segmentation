import tempfile
from pathlib import Path
import unittest

import torch
import numpy as np
from src.evaluate import evaluate


class EvaluateTest(unittest.TestCase):
    def test_macro_average_uneven_batches_and_saved_predictions(self):
        batches = [
            {"image": torch.full((2, 1, 2, 2), 10.),
             "mask": torch.ones(2, 1, 2, 2), "id": ["a", "b"]},
            {"image": torch.full((1, 1, 2, 2), -10.),
             "mask": torch.ones(1, 1, 2, 2), "id": ["c"]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            predictions = Path(directory) / "predictions"
            records, means = evaluate(torch.nn.Identity(), batches, torch.device("cpu"),
                                      prediction_dir=predictions)
            self.assertEqual([r["dice"] for r in records], [1., 1., 0.])
            self.assertAlmostEqual(means["dice"], 2 / 3)
            with np.load(predictions / "c.npz") as data:
                self.assertEqual(data["probability"].shape, (2, 2))
                self.assertTrue((data["probability"] < 0.5).all())

    def test_rejects_nonfinite_logits(self):
        batch = {"image": torch.full((1, 1, 1, 1), float("nan")),
                 "mask": torch.ones(1, 1, 1, 1), "id": ["x"]}
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            evaluate(torch.nn.Identity(), [batch], torch.device("cpu"))
