"""Validate public inputs before they reach the sampler or predictor."""

import unittest
from unittest.mock import patch

import numpy as np

from impellerdiff.inference import generate, predict

DESIGN = [2.5, 1.2, 3, 3.5, 0.15, 0.523599, 50]


class TestInferenceInputs(unittest.TestCase):
    def test_invalid_design_coordinates(self):
        for design, message in (
            ([DESIGN], "one design"),
            (np.asarray(DESIGN, dtype=complex) + 1j, "real number"),
            ([2.5, True, *DESIGN[2:]], "H/T"),
            ([*DESIGN[:5], 30, 50], "radians"),
            ([*DESIGN[:-1], None], "Re"),
            ([*DESIGN[:-1], 10**500], "Re"),
            ([*DESIGN[:-1], np.inf], "Re"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                predict(design)

    def test_invalid_target(self):
        for value in (True, np.bool_(True), None, "1", 1j, [1], np.array([1, 2]), 10**500):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Target power"):
                generate(value)

    def test_float16_power_scale(self):
        with np.errstate(over="raise"):
            low_precision = generate(np.float16(1), count=1)
        self.assertTrue(low_precision.equals(generate(1.0, count=1)))

    def test_invalid_sampling_options(self):
        for options, message in (
            ({"seed": True}, "seed"),
            ({"seed": 2**64}, "seed"),
            ({"count": True}, "count"),
            ({"device": []}, "cpu"),
            ({"fold": np.array(["primary"])}, "fold"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                generate(1.0, **options)

    def test_unavailable_cuda(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
                generate(1.0, device="cuda")
