"""Exercise the trainer on synthetic tensors, without training SegFormer."""
import logging
from pathlib import Path
import tempfile
import unittest

import torch
from tracks.long.train import bce_dice, epoch_pass, save_checkpoint


class TrainingTest(unittest.TestCase):
    def test_synthetic_optimization_and_validation(self):
        torch.manual_seed(0)
        model = torch.nn.Conv2d(3, 1, 1)
        batch = {"image": torch.randn(2, 3, 8, 8), "mask": torch.ones(2, 1, 8, 8)}
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        before = model.weight.detach().clone()
        stats = epoch_pass(model, [batch], torch.device("cpu"), False,
                           logging.getLogger("test"), 20, optimizer, scaler)
        self.assertFalse(torch.equal(before, model.weight))
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in stats.values()))
        before = model.weight.detach().clone()
        epoch_pass(model, [batch], torch.device("cpu"), False, logging.getLogger("test"), 20)
        self.assertTrue(torch.equal(before, model.weight))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pth"
            save_checkpoint(path, {"model": model.state_dict(), "epoch": 1})
            self.assertEqual(torch.load(path, weights_only=True)["epoch"], 1)
            self.assertFalse(path.with_suffix(".tmp").exists())

    def test_loss_stability(self):
        logits = torch.tensor([100., -100.]).view(1, 1, 1, 2).requires_grad_()
        loss = bce_dice(logits, torch.tensor([1., 0.]).view_as(logits))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
