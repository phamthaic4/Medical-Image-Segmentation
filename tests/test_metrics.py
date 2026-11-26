import unittest
import torch
from src.metrics import compute_metrics


class MetricsTest(unittest.TestCase):
    def test_known_counts(self):
        pred = torch.cat([torch.ones(900), torch.zeros(200)])
        mask = torch.cat([torch.ones(800), torch.zeros(100), torch.ones(200)])
        result = compute_metrics((pred * 20 - 10).view(1, 1, 1, -1), mask.view(1, 1, 1, -1))
        self.assertAlmostEqual(result["dice"].item(), 1600 / 1900, places=6)
        self.assertAlmostEqual(result["iou"].item(), 800 / 1100, places=6)
        self.assertAlmostEqual(result["precision"].item(), 800 / 900, places=6)
        self.assertAlmostEqual(result["recall"].item(), 0.8, places=6)

    def test_perfect_and_empty_per_image(self):
        mask = torch.tensor([[[[1., 0.]]], [[[0., 0.]]]])
        result = compute_metrics(mask * 20 - 10, mask)
        for values in result.values():
            self.assertEqual(values.tolist(), [1., 1.])

    def test_no_overlap(self):
        mask = torch.tensor([[[[1., 0.]]]])
        result = compute_metrics((1 - mask) * 20 - 10, mask)
        for values in result.values():
            self.assertEqual(values.item(), 0.)
