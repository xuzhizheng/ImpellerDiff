"""Check that the Figure 4 labels remain on the page without system fonts."""

import io
import unittest
from unittest.mock import patch

import matplotlib as mpl
import pymupdf as pm
from matplotlib.figure import Figure

from experiments.figures import flow, typography
from impellerdiff.paths import FLUENT


class TestPlotFonts(unittest.TestCase):
    def test_arial_preferred(self):
        with patch.object(typography, "findfont", return_value="arial.ttf"):
            self.assertEqual(typography.figure_family(), "Arial")

    def test_table_bounds_without_arial(self):
        # Render the actual labels without rebuilding the flow maps.
        with mpl.rc_context(), patch.object(typography, "findfont", side_effect=ValueError):
            flow.type_setup()
            self.assertEqual(mpl.rcParams["font.family"], ["DejaVu Sans"])
            fig = Figure(figsize=(flow.W / 25.4, flow.H / 25.4))
            _, rows, _ = flow.read_inputs(FLUENT)
            with patch.object(flow, "fig", fig, create=True):
                flow.keys()
                flow.powers(rows)
            with io.BytesIO() as buffer:
                fig.savefig(buffer, format="pdf")
                with pm.open(stream=buffer.getvalue(), filetype="pdf") as pdf:
                    page = pdf[0]
                    self.assertIn("+10.84", page.get_text())
                    self.assertIn("14/15 within ±10%", page.get_text())
                    for word in page.get_text("words", clip=pm.INFINITE_RECT()):
                        self.assertTrue(page.rect.contains(pm.Rect(word[:4])), word[4])
