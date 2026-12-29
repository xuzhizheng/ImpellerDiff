"""Regression and data-integrity checks for Tables 3 and S10–S14."""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.analysis import runtime
from experiments.controlled import steady, study, transport
from impellerdiff.paths import CONTROLLED, RESULTS


def rows(folder, name):
    with (folder / name).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


class TestControlled(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)

    def test_power_contrast_and_balance(self):
        study.run(self.output)
        contrast = {int(r["Re"]): r for r in rows(self.output, "power_contrasts.csv")}
        self.assertEqual(len(contrast), 9)
        self.assertLess(float(contrast[40]["Fluent"]), 0)
        self.assertGreater(float(contrast[40]["surrogate"]), 0)
        self.assertGreater(float(contrast[50]["Fluent"]), 0)
        counts = rows(self.output, "energy_screen.csv")
        self.assertEqual(sum(int(r["within_balance"]) for r in counts), 27)
        self.assertEqual(
            [int(r["Re"]) for r in rows(self.output, "table_S11.csv")], [5, 10, 20, 40, 50]
        )
        self.assertEqual(
            [round(float(r["interaction_pp"]), 3) for r in rows(self.output, "table_S12.csv")],
            [0.235, 1.148, 1.903],
        )

    def test_layers_and_mixing(self):
        transport.run(CONTROLLED, self.output)
        layers = rows(self.output, "table_S13.csv")
        self.assertAlmostEqual(float(layers[0]["top_current_pct"]), 91.75, places=2)
        self.assertAlmostEqual(float(layers[0]["top_origin_pct"]), 91.77, places=2)
        mixing = rows(self.output, "table_S14.csv")
        self.assertEqual(len(mixing), 15)
        self.assertLess(max(abs(float(r["power_error_pct"])) for r in mixing), 0.483)
        pairs = rows(self.output, "mixing_pairs.csv")
        self.assertEqual(len(pairs), 12)
        by_id = {r["variant"]: float(r["time_change_pct"]) for r in pairs}
        for key, expected in zip(["P10_G5", "P40_G5", "P80_G5"], [-2.81, -3.10, -7.84]):
            self.assertAlmostEqual(by_id[key], expected, places=2)

    def test_missing_observation(self):
        for src in CONTROLLED.glob("*.csv"):
            shutil.copyfile(src, self.output / src.name)
        torque = self.output / "torque.csv"
        torque.write_bytes(b"".join(torque.read_bytes().splitlines(keepends=True)[:-1]))
        with self.assertRaises(ValueError):
            steady.run(self.output, self.output)
        curves = self.output / "tracer_curves.csv"
        curves.write_bytes(b"".join(curves.read_bytes().splitlines(keepends=True)[:-1]))
        with self.assertRaises(ValueError):
            transport.run(self.output, self.output)

    def test_table_3(self):
        folder = RESULTS / "timing"
        runtime.run(folder, self.output)
        summary = rows(self.output, "T3_timing.csv")
        self.assertEqual([r["requests_per_method"] for r in summary], ["3", "3", "960", "960"])
        self.assertEqual(
            [r["time_saved_pct"] for r in summary], ["90.14", "98.53", "75.71", "53.81"]
        )
        for src in folder.glob("*.csv"):
            shutil.copyfile(src, self.output / src.name)
        cpu = self.output / "measurements_cpu.csv"
        with cpu.open("ab") as stream:
            stream.write(cpu.read_bytes().splitlines(keepends=True)[-1])
        with self.assertRaises(ValueError):
            runtime.run(self.output, self.output)
