import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from torch.nn import functional as F

from experiments.baselines.models import Distribution, fit, net
from impellerdiff.forward import (
    DEFAULT_DATA,
    FEATURES,
    as_features,
    load_data,
    load_predictor,
    new_tree,
    trend_basis,
)
from impellerdiff.inverse import LocalModel, Scenario, continuous, encode
from impellerdiff.paths import SEEDS, SPLITS
from impellerdiff.physics import PhysicsGenerator, log_pi


def tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def execute(name, mode, frame, roles, results, models, ablation):
    dest = results / name
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / (mode + ".csv.gz")
    if out.exists():
        return
    torch.manual_seed(20261205)
    parts = {r: np.flatnonzero(roles == r) for r in ("train", "val", "cal", "test")}
    tr, va, te = [parts[r] for r in ("train", "val", "test")]
    model = load_predictor(models / name)
    raw = frame[FEATURES].to_numpy()
    y = frame.Np.to_numpy()
    z = encode(raw)
    cond = log_pi(raw, y)
    if mode == "forward":
        x = as_features(raw)
        xt = tensor(z)
        response = tensor(np.log(y))[:, None]
        mlp = net(7, 1)
        fit(mlp, xt[tr], response[tr], xt[va], response[va], lambda a, b: F.mse_loss(mlp(a), b))
        tree = new_tree(7, 4).fit(x[tr], y[tr])
        pred = {
            "MLP": mlp(xt[te]).detach().numpy().ravel().__array__(),
            "direct_XGB": tree.predict(x[te]),
            "trend": np.exp(trend_basis(x[te]) @ model.coefficients) / raw[te, -1],
            "trend_XGB": model.predict(raw[te]),
        }
        pred["MLP"] = np.exp(pred["MLP"])
        pw = np.exp(cond[te]) / 300000
        result = pd.DataFrame({"id": frame.mixer_id.iloc[te], "Np": y[te], "W": pw, **pred})
        rows = []
        for key, v in pred.items():
            p = pw * v / y[te]
            rows.append(
                [
                    key,
                    abs(p - pw).mean(),
                    r2_score(pw, p),
                    abs(v - y[te]).mean(),
                    r2_score(y[te], v),
                ]
            )
        pd.DataFrame(rows, columns=["model", "MAE_W", "R2_W", "MAE_Np", "R2_Np"]).to_csv(
            dest / "forward_metrics.csv", index=False
        )
    else:
        targets = pd.read_csv(ablation / name / "targets.csv").target_W.to_numpy()
        ts = np.repeat(targets, 32)
        logt = np.log(ts * 300000)
        physics = PhysicsGenerator(
            model, json.loads((models / name / "calibration.json").read_text())
        )
        if mode == "search":
            search = LocalModel(frame, parts, model)
        if mode in ("MDN", "cINN", "cVAE"):
            c = tensor((cond - cond[tr].mean()) / cond[tr].std())[:, None]
            ct = tensor((logt - cond[tr].mean()) / cond[tr].std())[:, None]
            zeros = z[:, 5] == 0
            gate = net(1, 1)
            if zeros[tr].any():
                labels = tensor(zeros)[:, None]
                fit(
                    gate,
                    c[tr],
                    labels[tr],
                    c[va],
                    labels[va],
                    lambda a, b: F.binary_cross_entropy_with_logits(gate(a), b),
                )
            branches = {}
            for atom in (False, True):
                idx = tr[zeros[tr] == atom]
                if not len(idx):
                    continue
                val = va[zeros[va] == atom]
                dims = 5 if atom else 6
                data = torch.logit(tensor(z[:, :dims]), eps=1e-6) / 2
                best = float("inf")
                for k in [4, 8, 16] if mode == "MDN" else [4]:
                    m = Distribution(mode, dims, k)
                    score = fit(m, data[idx], c[idx], data[val], c[val], m.loss)
                    if score < best:
                        best, branches[atom] = score, m
            torch.save(
                {
                    "gate": gate.state_dict(),
                    "branches": {a: (m.k, m.state_dict()) for a, m in branches.items()},
                    "condition": [cond[tr].mean(), cond[tr].std()],
                },
                models / name / (mode + ".pt"),
            )
        records = []
        for seed in SEEDS:
            start = time.perf_counter()
            if mode == "search":
                samples = []
                costs = []
                for t in targets:
                    answer = continuous(search, t, Scenario(0.3, 1000, 1), 32, seed)
                    proposals = answer["proposals"]
                    samples.extend(
                        [[row[f] for f in FEATURES] for row in proposals]
                        + [[np.nan] * 8] * (32 - len(proposals))
                    )
                    costs.extend([answer["model_calls"] / 32] * 32)
                a = np.asarray(samples)
            else:
                if mode == "uniform":
                    g = np.random.default_rng(seed).uniform(size=(len(ts), 6))
                else:
                    with torch.no_grad():
                        torch.manual_seed(seed)
                        atom = (
                            (torch.rand(len(ts)) < gate(ct).sigmoid().flatten())
                            if True in branches
                            else torch.zeros(len(ts), dtype=torch.bool)
                        )
                        g = np.zeros((len(ts), 6))
                        for flag, m in branches.items():
                            mask = atom == flag
                            if mask.any():
                                g[mask.numpy(), : m.d] = (2 * m.sample(ct[mask])).sigmoid().numpy()
                a = physics.solve_geometry(g, logt, seed + 1)["raw"]
                costs = np.full(len(a), 2)
            elapsed = time.perf_counter() - start
            exists = np.isfinite(a).all(1)
            ratios = []
            for speed in (1, 0.99, 1.01):
                v = a.copy()
                v[:, -1] *= speed
                valid = exists & (v[:, -1] >= 1 - 1e-10) & (v[:, -1] <= 100 + 1e-10)
                r = np.full(len(a), np.nan)
                if valid.any():
                    r[valid] = np.exp(log_pi(v[valid], model.predict(v[valid])) - logt[valid])
                ratios.append(r)
            rr = np.asarray(ratios)
            ok = (rr >= 0.95) & (rr <= 1.05)
            angle = (
                np.ones(len(a), bool)
                if name == "primary"
                else (np.minimum(5 * encode(a)[:, 5], 4.999999) // 1 == int(name[-1]) - 1)
            )
            df = pd.DataFrame(a, columns=FEATURES).assign(
                method=mode,
                seed=seed,
                target_id=np.repeat(np.arange(32), 32),
                slot=np.tile(np.arange(32), 32),
                target_W=ts,
                nominal=ok[0],
                robust=ok.all(0),
                abs_rel=abs(rr[0] - 1),
                angle_robust=angle & ok.all(0),
                nom_ratio=rr[0],
                minus_ratio=rr[1],
                plus_ratio=rr[2],
                calls=costs,
                seconds_per_slot=elapsed / len(ts),
            )
            records.append(df)
        result = pd.concat(records)
    tmp = out.with_suffix(".partial")
    result.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(out)
    print(name, mode, flush=True)


def main(results, models, ablation):
    torch.set_num_threads(2)
    folder = SPLITS
    manifest = json.loads((folder / "manifest.json").read_text())
    for path, h in [
        (DEFAULT_DATA, manifest["raw_sha256"]),
        (folder / "assignments.csv", manifest["outputs"]["assignments.csv"]),
    ]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == h
    f = load_data()
    a = pd.read_csv(folder / "assignments.csv")
    np.testing.assert_array_equal(f.mixer_id, a.mixer_id)
    for n in ["primary", *a.filter(like="angle_fold").columns]:
        for m in ("forward", "uniform", "search", "cVAE", "MDN", "cINN"):
            execute(n, m, f, a[n].to_numpy(), results, models, ablation)
