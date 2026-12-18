"""Small CPU checks of the training and sampling interfaces."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.baselines.models import Distribution
from experiments.pipeline import train
from impellerdiff.diffusion import fit_diffusion, sample_diffusion


class TestModels(unittest.TestCase):
    def test_diffusion_checkpoint(self):
        self.assertTrue(callable(train))
        rng = np.random.default_rng(45)
        geometry = rng.uniform(size=(64, 6))
        condition = rng.uniform(5, 15, size=64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "geometry.pt"
            with torch.random.fork_rng(devices=[]):
                fit_diffusion(
                    geometry[:48],
                    condition[:48],
                    geometry[48:],
                    condition[48:],
                    path,
                    weights=np.ones(48),
                    steps=2,
                    batch_size=8,
                    threads=1,
                    device="cpu",
                )
                sample = sample_diffusion(path, 10, 4, 103, device="cpu")
            self.assertEqual(sample.shape, (4, 6))
            self.assertTrue(((sample >= 0) & (sample <= 1)).all())

    def test_conditional_distributions(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(23)
            c = torch.zeros(4, 1)
            for kind in ("cVAE", "cINN", "MDN"):
                for dim in (5, 6):
                    model = Distribution(kind, dim)
                    sample = model.sample(c)
                    self.assertEqual(tuple(sample.shape), (4, dim))
                    loss = model.loss(sample.detach(), c)
                    self.assertTrue(torch.isfinite(loss).item())
                    loss.backward()
