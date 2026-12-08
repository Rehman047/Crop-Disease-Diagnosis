"""Grad-CAM on a model with a GRU in eval mode (cuDNN RNN backward needs training mode; the CAM disables cuDNN locally)."""
import unittest

import torch
import torch.nn as nn

from src.explain import GradCAM


class TinyFused(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU())
        self.gru = nn.GRU(5, 6, batch_first=True)
        self.head = nn.Linear(4 + 6, 3)

    def forward(self, x, ids, mask):
        f = self.features(x).mean((2, 3))
        _, h = self.gru(ids)
        return self.head(torch.cat([f, h[-1]], 1)), {}


class TestGradCAMWithGRU(unittest.TestCase):
    def test_cam_runs_in_eval_mode_is_finite_and_restores_cudnn_flag(self):
        m = TinyFused().eval()
        before = torch.backends.cudnn.enabled
        cam, logits = GradCAM(m)(torch.randn(2, 3, 16, 16), torch.randn(2, 7, 5), torch.ones(2, 7))
        self.assertEqual(tuple(cam.shape), (2, 16, 16))
        self.assertTrue(torch.isfinite(cam).all())
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertEqual(torch.backends.cudnn.enabled, before)
        self.assertFalse(m.training)


if __name__ == "__main__":
    unittest.main()
