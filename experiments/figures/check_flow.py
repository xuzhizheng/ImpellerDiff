"""Inspect the actual one-page export, source CSV, nominal map data and font embedding."""

import csv
import hashlib
import json
from xml.etree import ElementTree as ET

import numpy as np
import pymupdf as pm
from PIL import Image

from experiments.figures.typography import figure_family


def sha(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def check(out, data):
    source = read(data / "evidence.json")
    for n, h in source["plot_input_sha256"].items():
        assert sha(data / n) == h, n
    sweep = rows(data / "power_15.csv")
    main = rows(data / "power_15.csv")
    assert len(sweep) == len({(d["case"], d["speed"]) for d in sweep}) == 15
    assert len(main) == 15 and main == [d for d in sweep if d["included"] == "True"]
    assert [d["case"] + "_" + d["speed"] for d in main] == [
        f"{k}_{s}" for k in ("S1", "S2", "S3", "S4", "S5") for s in ("minus", "nominal", "plus")
    ]
    qual = [d for d in sweep if d["qualified"] == "True"]
    assert len(qual) == 15
    for d in sweep:
        if d["qualified"] == "True":
            power, target = map(float, (d["Fluent_W"], d["target_W"]))
            assert (0.9 * target <= power <= 1.1 * target) == (d["inside_10pct"] == "True")
            assert abs(float(d["Fluent_pct"]) - 100 * (power / target - 1)) < 1e-10
        else:
            assert all(not d[k] for k in ("Fluent_W", "Fluent_pct", "inside_10pct"))
    history = rows(data / "torque_history.csv")
    assert len(history) == 982
    assert [d["case"] + "_" + d["speed"] for d in main if d["inside_10pct"] != "True"] == [
        "S1_plus"
    ]
    for d in main:
        h = [q for q in history if q["case"] == d["case"] and q["speed"] == d["speed"]]
        assert [int(q["step"]) for q in h] == list(range(200, int(d["iteration"]) + 1, 200))
        T = float(h[-1]["rotor_mNm"]) * 0.001
        assert abs(2 * np.pi * float(d["rpm"]) / 60 * T - float(d["Fluent_W"])) < 1e-10
        assert abs(float(h[-1]["imbalance_pct"]) - float(d["imbalance_pct"])) < 1e-9
        assert float(d["imbalance_pct"]) < 2 and float(d["continuity"]) < 1e-4
    assert all(s["qualified"] == "True" for s in sweep)
    assert [d["case"] + "_" + d["speed"] for d in main if int(d["native_exit"]) != 0] == ["S5_plus"]
    for name in ("S1", "S2", "S3", "S4", "S5"):
        series = [q for q in history if q["case"] == name and q["speed"] == "nominal"]
        assert (
            len(series)
            == int(
                next(r["iteration"] for r in main if r["case"] == name and r["speed"] == "nominal")
            )
            // 200
        )
        if name == "S5":
            assert min(-float(q["stationary_mNm"]) for q in series) < 0
        settings = [v for v in source["qualified_sources"].values() if v["case"] == name]
        assert len(settings) == 3 and len({s["mesh_sha256"] for s in settings}) == 1
        for s in settings:
            assert all(s["native_checks"].values()) and s["files_verified_against_review"]
    bounds = {}
    for d in read(data / "designs.json"):
        with np.load(data / (d["case"] + "_sections.npz"), allow_pickle=False) as z:
            for k in ("xz", "xy"):
                tris = z[k + "_triangles"]
                xy = z[k + "_points"][tris]
                a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
                areas = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
                assert (areas > 0).all()
                assert len(areas) == len(z[k + "_speed"]) and 50_000 < len(areas)
                speed = z[k + "_speed"] / d["tip_m_s"]
                assert speed.min() >= 0 and speed.max() <= 1.01
                pressure = z[k + "_pressure"] / (500 * d["tip_m_s"] ** 2)
                if k == "xy":
                    assert -5 < pressure.min() < 0 < pressure.max() < 5
                bounds[d["case"] + "_" + k] = dict(
                    facets=len(areas),
                    speed_ratio=[float(speed.min()), float(speed.max())],
                    Cp=[float(pressure.min()), float(pressure.max())],
                )

    pdf = pm.open(out / "cases_fluent.pdf")
    assert len(pdf) == 1
    p = pdf[0]
    size = [v * 25.4 / 72 for v in (p.rect.width, p.rect.height)]
    print("Size mm", size, flush=True)
    assert abs(size[0] - 183) < 0.01 and abs(size[1] - 240) < 0.01
    txt = p.get_text()
    assert "\ufffd" not in txt and "\u25a1" not in txt
    for d in main:
        assert f"{float(d['continuity']) * 1e6:.2f}" in txt
        assert f"{float(d['imbalance_pct']):.2f}" in txt
        if d["speed"] == "nominal":
            tm = float(
                [q for q in history if q["case"] == d["case"] and q["speed"] == d["speed"]][-1][
                    "rotor_mNm"
                ]
            )
            assert f"{tm:.2f}" in txt and f"{int(d['iteration']):,} iterations" in txt
        for k, fmt in [
            ("Fluent_W", "#.5g"),
            ("predicted_W", "#.5g"),
            ("Np", ".3f"),
            ("rpm", ".2f"),
            ("predicted_pct", "+.2f"),
            ("Fluent_pct", "+.2f"),
            ("target_W", "#.5g"),
        ]:
            expected = format(float(d[k]), fmt).replace("-", "−")
            assert expected in txt, (d["case"], k, expected)
    assert (
        "S2" in txt
        and "S3" in txt
        and "±10%" in txt
        and "S1" in txt
        and "14/15 within" in txt
        and "+10.84" in txt
        and "15/15 qualified" in txt
    )
    assert txt.count("20 mm") == 1 and txt.count("25 mm") == 1
    assert (
        "4/5 designs within ±10% at all speeds" in txt
        and "S4" in txt
        and "S5" in txt
        and "vs iteration" in txt
    )
    expected_font = figure_family().replace(" ", "")
    fonts = []
    for row in p.get_fonts():
        assert len(pdf.extract_font(row[0])[3]) > 0 and row[2] != "Type3"
        assert row[3].split("+")[-1].startswith(expected_font), row
        fonts.append(list(row[1:4]))
    print("Embedded fonts", fonts)
    spans = [
        s
        for block in p.get_text("dict", flags=pm.TEXT_PRESERVE_WHITESPACE)["blocks"]
        if "lines" in block
        for line in block["lines"]
        for s in line["spans"]
        if s["text"].strip()
    ]
    sizes = sorted(set(round(s["size"], 2) for s in spans))
    print("Text sizes", sizes)
    for s in spans:
        assert s["color"] == 0 and s["font"].startswith(expected_font), (
            s["text"],
            s["font"],
            s["color"],
        )
        assert p.rect.contains(pm.Rect(s["bbox"])), s["text"]
        assert 5.64 <= s["size"] <= 7.001 or (
            abs(s["size"] - 8) < 0.01 and s["text"].strip() in list("abcdefg")
        ), s
    # Check the actual PDF strokes: all long horizontal lines in the table
    # are solid black; no long rules remain between panels or the five cases.
    rules = []
    for line in p.get_drawings():
        if line["type"] != "s" or len(line["items"]) != 1 or line["items"][0][0] != "l":
            continue
        x0, y0, x1, y1 = [u * 25.4 / 72 for u in line["rect"]]
        if abs(y1 - y0) > 0.01 or x1 - x0 < 19:
            continue
        assert not (y0 < 166 and x1 - x0 > 100), line["rect"]
        if x0 < 2 and y0 > 167 and x1 > 105:
            assert (
                line["color"] == (0.0, 0.0, 0.0)
                and line["stroke_opacity"] == 1
                and line["dashes"].replace(" ", "") == "[]0"
            ), line
            rules.append([round(y0, 2), round(line["width"], 2)])
    assert len(rules) == 7, rules
    print("Solid black table lines", rules, flush=True)
    imgs = p.get_image_info()
    dpi = [
        (
            i["width"] * 72 / (i["bbox"][2] - i["bbox"][0]),
            i["height"] * 72 / (i["bbox"][3] - i["bbox"][1]),
        )
        for i in imgs
    ]
    print("Raster dpi", dpi)
    assert len(imgs) == 15 and min(min(x) for x in dpi) > 595
    field_sha = [
        hashlib.sha256(pm.Pixmap(pdf, i["xref"]).samples).hexdigest()
        for i in p.get_image_info(xrefs=True)
    ]

    def inspect_page(page):
        ink = [
            s
            for block in page.get_text("dict", flags=pm.TEXT_PRESERVE_WHITESPACE)["blocks"]
            if "lines" in block
            for line in block["lines"]
            for s in line["spans"]
            if s["text"].strip()
        ]
        coverage_mm2 = [
            pm.Rect(item["bbox"]).get_area() * (25.4 / 72) ** 2 for item in page.get_image_info()
        ]
        return dict(
            median_pt=round(float(np.median([s["size"] for s in ink])), 2),
            min_pt=round(min(s["size"] for s in ink), 2),
            image_area_mm2=round(sum(coverage_mm2), 2),
            images_mm2=coverage_mm2,
        )

    # Compare ink extents instead of the line metrics, which include extra leading.
    boxes = []
    for s in spans:
        rect = pm.Rect(s["bbox"])
        rect.y0 = s["origin"][1] - s["size"] * 0.75
        rect.y1 = s["origin"][1] + s["size"] * 0.14
        boxes.append((s["text"].strip(), rect))
    overlap = []
    for i, (t1, a) in enumerate(boxes):
        for t2, b in boxes[i + 1 :]:
            cross = a & b
            if cross.width > 0.56 and cross.height > 0.65:
                overlap.append([t1, t2, round(cross.width, 3), round(cross.height, 3)])
    print("Label overlaps", overlap)
    assert not overlap, overlap
    comparison = {"current": inspect_page(p)}
    assert len(set(field_sha)) == 15
    with Image.open(out / "cases_fluent.png") as im:
        assert min(im.info["dpi"]) > 599
        px = im.size
        assert all(abs(v / 600 * 25.4 - w) < 0.05 for v, w in zip(px, size))
        im.verify()
    doc = ET.parse(out / "cases_fluent.svg")
    nodes = doc.findall(".//{http://www.w3.org/2000/svg}text")
    raster = doc.findall(".//{http://www.w3.org/2000/svg}image")
    assert len(nodes) > 228 and len(raster) == 15
    assert all(
        "fill:" not in x.get("style", "") or "fill: #000000" in x.get("style", "") for x in nodes
    )
    assert all(
        x.attrib["{http://www.w3.org/1999/xlink}href"].startswith("data:image/png") for x in raster
    )
    svg_text = " ".join("".join(n.itertext()) for n in nodes)
    for s in ("14/15 within ±10%", "15/15 qualified", "S4", "S5", "+10.84", "31.227", "−1.24"):
        assert s in svg_text, s
    # Check that the bars, plot annotations and numeric labels survive SVG export.
    for item in main:
        for field, fmt in [
            ("Fluent_W", "#.5g"),
            ("predicted_W", "#.5g"),
            ("rpm", ".2f"),
            ("Np", ".3f"),
            ("Fluent_pct", "+.2f"),
            ("predicted_pct", "+.2f"),
        ]:
            sign = format(float(item[field]), fmt).replace("-", "−")
            assert sign in svg_text, (item["case"], field, sign)
    summary = dict(
        page_mm=size,
        size_comparison=comparison,
        overlap_check=overlap,
        text_colour="#000000",
        text_runs_checked=len(spans),
        table_solid_black_lines_mm_pt=rules,
        field_sha256=field_sha,
        PNG_pixels=px,
        embedded_fonts=fonts,
        embedded_images_dpi=dpi,
        svg_text_nodes=len(nodes),
        text_pt=sizes,
        source_field_ranges=bounds,
        checked_slots=len(sweep),
        qualified=len(qual),
        plotted_slots=len(main),
        plotted_hits=sum(d["inside_10pct"] == "True" for d in main),
        verified_numeric_fields_per_slot=9,
        torque_points_checked=len(history),
        export_sha256={
            f.name: sha(f)
            for f in sorted(out.glob("cases_fluent.*"))
            if f.suffix in (".pdf", ".svg", ".png")
        },
    )
    (out / "figure_checks.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pdf.close()
    print("PASS", px, len(nodes), "SVG text nodes")
