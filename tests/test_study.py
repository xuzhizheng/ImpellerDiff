"""Offline checks for the public interface, physical units and study material."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.analysis.metrics import validate_flow
from impellerdiff.dimensional import power_factor
from impellerdiff.inference import generate, predict
from impellerdiff.integrity import FIGURES
from impellerdiff.inverse import decode, encode
from impellerdiff.paths import ABLATION, FOLDS, RESULTS, ROOT
from impellerdiff.physics import GRID, band_segments

DESIGN = [2.5, 1.2, 3, 3.5, 0.15, 0.523599, 50]


class TestStudy(unittest.TestCase):
    def test_figure_files(self):
        formats = {".pdf", ".png", ".svg", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".gif"}
        files = {
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / "figures").rglob("*")
            if p.is_file() and p.suffix.lower() in formats
        }
        self.assertEqual(files, set(FIGURES.values()))

    def test_s1_miss_counts(self):
        targets = pd.read_csv(RESULTS / "supplement/targets.csv")
        grid = pd.MultiIndex.from_product([FOLDS, range(32)])
        self.assertTrue(targets.set_index(["split", "target_index"]).index.equals(grid))
        for fold in FOLDS:
            data = pd.read_csv(
                ABLATION / fold / "designs.csv.gz",
                usecols=["method", "target_id", "target_W", "robust"],
            )
            groups = data[data.method == "DDOM+A+B"].groupby("target_id")
            ref = targets[targets.split == fold]
            np.testing.assert_array_equal(groups.size(), np.full(32, 320))
            np.testing.assert_allclose(groups.target_W.first(), ref.target_W, rtol=1e-12)
            np.testing.assert_array_equal(320 - groups.robust.sum(), ref.misses_of_320)

    def test_coordinate_round_trip(self):
        unit = np.array([[0.0] * 7, [0.5] * 7, [1.0] * 7])
        raw = decode(unit)
        np.testing.assert_allclose(encode(raw), unit, atol=1e-12)
        np.testing.assert_array_equal(raw[:, 3], raw[:, 4])
        np.testing.assert_allclose(raw[:, -1], [1, 10, 100])

    def test_shaft_power(self):
        row = predict(DESIGN).iloc[0]
        self.assertAlmostEqual(row.D_mm, 120)
        self.assertAlmostEqual(row.rpm, 208.33333333)
        self.assertAlmostEqual(row.Np, 3.82015583, places=5)
        self.assertAlmostEqual(row.nominal_W, 3.97932899, places=5)
        self.assertAlmostEqual(
            row.nominal_W, row.Np * 1000 * (row.rpm / 60) ** 3 * (row.D_mm / 1000) ** 5
        )
        self.assertAlmostEqual(row.nominal_W, row.Np * power_factor(2.5, 50, 0.30, 1000, 1))
        self.assertLess(row.minus_W, row.nominal_W)
        self.assertGreater(row.plus_W, row.nominal_W)

    def test_boundary_speeds(self):
        self.assertTrue(np.isnan(predict([*DESIGN[:-1], 1]).iloc[0].minus_W))
        self.assertTrue(np.isnan(predict([*DESIGN[:-1], 100]).iloc[0].plus_W))

    def test_invalid_inputs(self):
        for design in (DESIGN[:-1], [*DESIGN[:-2], 30, 50], [*DESIGN[:-1], np.nan]):
            with self.assertRaises(ValueError):
                predict(design)
        for target in (-1, 0, 1e6, np.nan):
            with self.assertRaises(ValueError):
                generate(target)
        with self.assertRaises(ValueError):
            generate(1, count=0)
        with self.assertRaises(ValueError):
            predict(DESIGN, fold="invalid")

    def test_flat_intervals(self):
        grid = np.zeros((2, len(GRID)))
        _, _, mass = band_segments(grid, np.array([0.0, 1.0]), 0)
        np.testing.assert_allclose(mass.sum(axis=1), [1.0, 0.0])
        _, _, mass = band_segments(grid, np.zeros(2), 0.15)
        self.assertFalse(mass.any())

    def test_cpu_generation(self):
        first = generate(1.0, count=4, seed=103)
        second = generate(1.0, count=4, seed=103)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), 4)
        self.assertTrue(first.Re.between(1, 100).all())
        powers = first[["minus_W", "nominal_W", "plus_W"]]
        np.testing.assert_array_equal(
            first.robust_surrogate, ((powers >= 0.95) & (powers <= 1.05)).all(axis=1)
        )
        for _, row in first.iterrows():
            design = row[["T/D", "H/T", "T/C", "D/W", "E/W", "theta", "Re"]].to_numpy(dtype=float)
            self.assertAlmostEqual(predict(design).iloc[0].nominal_W, row.nominal_W, places=6)

    def test_torque_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            cf = validate_flow(Path(directory))
            self.assertEqual(len(pd.read_csv(Path(directory) / "torque_checks.csv")), 982)
            self.assertEqual(int(cf.inside_5pct.sum()), 8)
            nominal = cf[cf.speed == "nominal"]
            self.assertEqual(list(nominal.loc[nominal.inside_5pct, "case"]), ["S3", "S4", "S5"])
            robust = cf.groupby("case").inside_5pct.all()
            self.assertEqual(list(robust[robust].index), ["S5"])
            self.assertEqual(int(cf.inside_10pct.sum()), 14)
            self.assertEqual(int(cf.groupby("case").inside_10pct.all().sum()), 4)
            self.assertEqual(cf.loc[~cf.inside_10pct, "case"].tolist(), ["S1"])
            self.assertEqual(cf.loc[cf.native_exit.ne(0), "case"].tolist(), ["S5"])


if __name__ == "__main__":
    unittest.main()
