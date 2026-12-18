"""Rebuild split manifests into a new directory from complete geometries."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from impellerdiff.dimensional import power_factor
from impellerdiff.forward import grouped_split, load_data, read_split
from impellerdiff.paths import SPLITS

GEOM = ["T/D", "H/T", "T/C", "D/W", "E/W", "theta"]
LOW = np.array([2, 1, 2, 3, 0.1, 0])
SPAN = np.array([2, 0.5, 3, 3, 0.1, np.pi / 3])
BUFFER = 0.02


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out, source):
    if sha(source) != json.loads((SPLITS / "manifest.json").read_text())["raw_sha256"]:
        raise ValueError("Unexpected SHA-256 for the mixing database")
    data = load_data(source)
    parts = read_split()
    primary = np.full(len(data), "", dtype=object)
    for role, ids in grouped_split(data).items():
        np.testing.assert_array_equal(parts[role], ids)
        primary[ids] = role
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(parts.values()))), np.arange(len(data))
    )
    geom = data.groupby(GEOM, sort=True).ngroup()
    assert (
        data.groupby(geom).apply(lambda g: len(set(primary[g.index])) == 1).all()
        if geom.duplicated().any()
        else True
    )
    table = pd.DataFrame(
        dict(filtered_index=data.index, mixer_id=data.mixer_id, geometry_id=geom, primary=primary)
    )
    z = (data[GEOM].to_numpy() - LOW) / SPAN
    angle = z[:, -1]
    bins = np.minimum((angle * 5).astype(int), 4)
    pool = primary == "train"
    power = data.Np.to_numpy() * power_factor(data["T/D"], data.Re, 0.30, 1000, 1)
    edges = np.geomspace(*np.quantile(power[pool], [0.01, 0.99]), 5)
    diagnostics = []
    distributions = []

    def audit(name, roles):
        train = roles == "train"
        tree = cKDTree(z[train])
        assert len(pd.DataFrame(dict(g=geom, r=roles)).drop_duplicates()) == geom.nunique()
        for role in ("train", "val", "cal", "test", "buffer"):
            mask = roles == role
            if not mask.any():
                continue
            dist = tree.query(z[mask], k=1)[0] if role != "train" else None
            if dist is not None:
                assert dist.min() > 0
            diagnostics.append(
                dict(
                    protocol=name,
                    role=role,
                    rows=int(mask.sum()),
                    geometries=geom[mask].nunique(),
                    nearest_train_min=None if dist is None else dist.min(),
                    nearest_train_median=None if dist is None else np.median(dist),
                    power_bin_counts=np.bincount(
                        np.searchsorted(edges, power[mask], side="right"), minlength=6
                    ).tolist(),
                )
            )
            for feature, values in list(data[GEOM + ["Re", "Np"]].items()) + [("power_W", power)]:
                q = np.quantile(values[mask], [0, 0.25, 0.5, 0.75, 1])
                distributions.append([name, role, feature, *q])

    audit("primary", primary)
    for k in range(5):
        lo, hi = k / 5, (k + 1) / 5
        test = pool & (bins == k)
        buffer = pool & ~test & (angle >= lo - BUFFER) & (angle <= hi + BUFFER)
        eligible = pool & ~test & ~buffer
        groups = np.random.default_rng(20261207 + k).permutation(np.unique(geom[eligible]))
        roles = np.full(len(data), "outside", dtype=object)
        for role, ids in zip(
            ("train", "val", "cal"),
            np.split(groups, [round(0.8 * len(groups)), round(0.9 * len(groups))]),
        ):
            roles[np.isin(geom, ids)] = role
        roles[test], roles[buffer] = "test", "buffer"
        name = f"angle_fold_{k + 1}"
        table[name] = roles
        assert np.all(roles[~pool] == "outside")
        gap = cKDTree(angle[roles == "test", None]).query(angle[eligible, None])[0].min()
        assert gap >= BUFFER
        audit(name, roles)
    np.testing.assert_array_equal(
        (table.filter(like="angle_fold") == "test").sum(axis=1), pool.astype(int)
    )
    out.mkdir(parents=True, exist_ok=False)
    table.to_csv(out / "assignments.csv", index=False)
    raw_ids = pd.read_csv(source, sep="\t", header=None, usecols=[0])[0]
    pd.DataFrame(
        {"mixer_id": raw_ids[~raw_ids.isin(data.mixer_id)], "reason": "simulation_failed"}
    ).to_csv(out / "exclusions.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "audit.csv", index=False)
    pd.DataFrame(
        distributions,
        columns=["protocol", "role", "variable", "min", "q25", "median", "q75", "max"],
    ).to_csv(out / "coverage.csv", index=False)
    manifest = dict(
        raw_sha256=sha(source),
        split_sha256=sha(SPLITS / "split.npz"),
        geometry_columns=GEOM,
        power_bin_edges_W=edges.tolist(),
        raw_audit=data.attrs["audit"],
        outputs={p.name: sha(p) for p in sorted(out.glob("*.csv"))},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
