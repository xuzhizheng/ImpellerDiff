"""Rebuild published comparisons from the bundled records and link the outputs offline."""

import hashlib
import json
import platform
import shutil
from html.parser import HTMLParser
from importlib.metadata import version
from pathlib import Path
from string import Template

from impellerdiff.integrity import reference_tables, verify
from impellerdiff.paths import FLUENT, RESULTS, ROOT, get, require, sha


def figure_four(dest):
    """Render the nominal sections and validate the complete three-speed comparison."""
    from experiments.figures.check_flow import check
    from experiments.figures.flow import render

    render(FLUENT, dest)
    check(dest, FLUENT)


class _LocalLinks(HTMLParser):
    """Reject missing outputs and links outside the portable report directory."""

    def __init__(self, dest):
        super().__init__()
        self.dest = dest.resolve()
        self.files = set()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in {"src", "href"}:
                path = (self.dest / value).resolve()
                require(
                    path.parent == self.dest
                    and path.name == value
                    and path.is_file()
                    and path.stat().st_size > 0,
                    f"Missing or invalid report file: {value}",
                )
                self.files.add(value)


def write_report(dest, record):
    """Populate the report from this run's CSV files, then check all linked files."""
    import pandas as pd

    scores = pd.read_csv(dest / "T2_inverse.csv")
    method = scores.loc[scores.method == "DDOM+A+B"].set_index("scheme", verify_integrity=True)
    cases = pd.read_csv(dest / "Fig4_Fluent.csv")
    nominal = cases.loc[cases.speed == "nominal"]
    mixing = pd.read_csv(dest / "table_S14.csv")
    p80 = mixing.loc[mixing.target_W == mixing.target_W.max()].set_index("geometry")

    def rate(scheme):
        row = method.loc[scheme]
        return f"{row.robust_mean_pct:.2f}%"

    def counts(scheme):
        row = method.loc[scheme]
        return f"{row.robust_hits:,} / {row.slots:,}"

    template = Template(Path(__file__).with_name("report.html").read_text(encoding="utf8"))
    page = template.substitute(
        primary=rate("primary"),
        primary_count=counts("primary"),
        angle=rate("angle_5fold"),
        angle_count=counts("angle_5fold"),
        target=f"{p80.loc['G1', 'target_W']:.3f}",
        g1=f"{p80.loc['G1', 't95_s']:.2f}",
        g5=f"{p80.loc['G5', 't95_s']:.2f}",
        nominal=f"{nominal.inside_5pct.sum()} of {len(nominal)}",
        points=f"{cases.inside_5pct.sum()} of {len(cases)}",
        robust=f"{cases.groupby('case').inside_5pct.all().sum()} of {cases.case.nunique()}",
        tables=len(record["matched_tables"]),
        inputs=len(get(ROOT / "checksums.json")),
    )
    # Include the HTML in the manifest, then publish it only after every link resolves.
    content = page.encode("utf8")
    record["output_sha256"]["index.html"] = hashlib.sha256(content).hexdigest()
    (dest / "replay.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    links = _LocalLinks(dest)
    links.feed(page)
    links.close()
    for name in record["matched_tables"]:
        require(name in links.files, f"Unlinked table: {name}")
    (dest / "index.html").write_bytes(content)
    print("Open", dest / "index.html")


def build(dest):
    """Perform an offline replay without retraining or starting a CFD solver."""
    import matplotlib as mpl

    from experiments.analysis import metrics
    from experiments.controlled import study
    from experiments.figures import mechanisms, supplement

    verify()
    metrics.tables(dest, check_source=False)
    with mpl.rc_context():
        mechanisms.render(RESULTS / "mechanisms", dest)
    with mpl.rc_context():
        study.plot_tables(dest)
    with mpl.rc_context():
        figure_four(dest)
    with mpl.rc_context():
        supplement.render(dest)
    for name in ("architecture.png", "mechanism_fluent.png"):
        shutil.copyfile(ROOT / "figures" / name, dest / name)

    packages = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "matplotlib", "PyMuPDF")
    record = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in packages},
        "input_manifest_sha256": sha(ROOT / "checksums.json"),
        "matched_tables": [path.name for path in reference_tables(full=True)]
        + ["feature_shares.csv"],
        "output_sha256": {p.name: sha(p) for p in sorted(dest.iterdir()) if p.is_file()},
    }
    write_report(dest, record)
