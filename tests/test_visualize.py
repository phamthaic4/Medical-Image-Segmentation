import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scripts.visualize import plot_curves, plot_predictions


class VisualizeTest(unittest.TestCase):
    def test_synthetic_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "predictions").mkdir()
            (root / "summary.json").write_text(json.dumps({"split": "val", "threshold": 0.5}))
            (root / "per_image.csv").write_text("id,dice\nsynthetic,0.5\n")
            np.savez(root / "predictions/synthetic.npz", image=np.zeros((3, 8, 8)),
                     mask=np.eye(8), probability=np.full((8, 8), 0.6))
            plot_predictions(root, root / "grid.png")
            (root / "log.csv").write_text(
                "epoch,train_loss,val_loss,train_dice,val_dice,lr\n1,0.5,0.6,0.7,0.6,0.001\n")
            plot_curves(root / "log.csv", root / "curves.png")
            for filename in ("grid.png", "curves.png"):
                self.assertGreater((root / filename).stat().st_size, 1000)
