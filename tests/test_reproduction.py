"""Guard the offline replay, portable report and public entry points."""

import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.analysis import metrics
from experiments.paper import _LocalLinks
from impellerdiff.cli import parser
from impellerdiff.integrity import check_tables, compare_table, reference_tables
from impellerdiff.paths import RESULTS, ROOT


class TestReproduction(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dest = Path(folder.name)

    def test_archived_predictions_without_database(self):
        with patch.object(metrics.fw, "load_data", side_effect=AssertionError("raw data access")):
            metrics.tables(self.dest, check_source=False)
        expected = set((RESULTS / "tables").glob("*.csv"))
        expected.update((RESULTS / "controlled").glob("*.csv"))
        self.assertEqual(set(reference_tables(full=True)), expected)
        self.assertEqual(len(expected), 22)
        self.assertEqual(len(reference_tables(full=False)), 12)
        # An absent output must fail even if all the other files match.
        (self.dest / "T5_heldout_angle.csv").unlink()
        with self.assertRaisesRegex(ValueError, "Missing output table T5_heldout_angle.csv"):
            check_tables(self.dest, full=True)

    def test_csv_shape_values_and_roundoff(self):
        expected = self.dest / "expected.csv"
        actual = self.dest / "output.csv"
        expected.write_text("case,value\nG1,0.123\n", encoding="utf-8-sig")
        actual.write_text("case,value\nG1,0.12300000001\n", encoding="utf8")
        compare_table(actual, expected)
        for body in ["", "G1,0.13", "G2,0.123", "G1,0.123,\n", "G1,0.123\nG2,0"]:
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, "output.csv at line"):
                actual.write_text("case,value\n" + body, encoding="utf8")
                compare_table(actual, expected)

    def test_report_rejects_invalid_links(self):
        (self.dest / "valid.csv").write_text("item,value\n", encoding="utf8")
        (self.dest / "empty.csv").touch()
        report = _LocalLinks(self.dest)
        report.feed('<a href="valid.csv">data</a>')
        self.assertEqual(report.files, {"valid.csv"})
        for link in ["absent.csv", "empty.csv", "../valid.csv", "https://example.org/"]:
            with self.subTest(link=link), self.assertRaisesRegex(ValueError, "report file"):
                _LocalLinks(self.dest).feed(f'<img src="{link}">')

    def test_figure_guides_and_commands(self):
        overview = (ROOT / "README.md").read_text(encoding="utf8")
        app = parser()
        for number, guide in [(3, "controlled"), (4, "validation")]:
            self.assertIn(f"[Reproduce Figure {number}](docs/{guide}.md)", overview)
            content = (ROOT / "docs" / f"{guide}.md").read_text(encoding="utf8")
            command = f"python reproduce.py fig{number}"
            self.assertIn(command, overview)
            self.assertIn(command, content)
            self.assertEqual(app.parse_args([f"fig{number}"]).command, f"fig{number}")
        self.assertIn("python reproduce.py paper", overview)
        self.assertEqual(app.parse_args(["paper"]).command, "paper")

    def test_local_markdown_destinations(self):
        for guide in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
            for link in re.findall(r"\]\(([^)]+)\)", guide.read_text(encoding="utf8")):
                if link.startswith(("https://", "http://")):
                    continue
                with self.subTest(guide=guide.name, link=link):
                    path, _, anchor = link.partition("#")
                    target = (guide.parent / path).resolve() if path else guide
                    self.assertTrue(target.is_relative_to(ROOT) and target.exists())
                    if anchor:
                        headings = re.findall(
                            r"^#+ (.+)$", target.read_text(encoding="utf8"), re.MULTILINE
                        )
                        self.assertIn(anchor, [h.lower().replace(" ", "-") for h in headings])
