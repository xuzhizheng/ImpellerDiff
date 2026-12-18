"""Conditional Gaussian diffusion for continuous, bounded tabular inverse design.

DDOM-style adaptation: condition the denoiser on the requested log power and use
classifier-free guidance. Sample 32 target bins evenly to cover operating points
throughout the range. This implementation uses a tabular residual MLP and DDIM.
"""

import json
import math
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED = 20261205
TIMES = 128
SAMPLING_STEPS = 40
HIDDEN = 128


class Denoiser(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(64), 12)))
        self.input = nn.Linear(dim, HIDDEN)
        self.context = nn.Sequential(nn.Linear(50, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, HIDDEN))
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(HIDDEN),
                nn.Linear(HIDDEN, HIDDEN),
                nn.SiLU(),
                nn.Linear(HIDDEN, HIDDEN),
            )
            for _ in range(3)
        )
        self.output = nn.Linear(HIDDEN, dim)

    def angles(self, scalar):
        angles = scalar.reshape(-1, 1) * self.freq
        return torch.cat((angles.cos(), angles.sin()), dim=1)

    def forward(self, noisy, times, cond, keep):
        context = torch.cat(
            (
                self.angles(times / (TIMES - 1)),
                self.angles(cond) * keep,
                cond.reshape(-1, 1) * keep,
                keep,
            ),
            dim=1,
        )
        embedding = self.context(context)
        hidden = self.input(noisy)
        for layer in self.layers:
            hidden = hidden + layer(hidden + embedding)
        return self.output(hidden)


def resolve(device):
    return (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )


def schedule(device):
    tt = torch.arange(TIMES + 1, dtype=torch.float64, device=device) / TIMES
    alpha = (((tt + 0.008) / 1.008) * (math.pi / 2)).cos().square()
    return (alpha[1:] / alpha[:-1]).clamp(0.001, 1).cumprod(dim=0).float()


def _arrays(x, c):
    x, c = np.asarray(x, dtype=np.float32), np.asarray(c, dtype=np.float32).reshape(-1)
    if x.ndim != 2 or len(x) == 0 or x.shape[1] == 0 or x.shape[0] != c.size:
        raise ValueError("Expected an (n,d) array and n finite log-power conditions.")
    if not (
        np.isfinite(c).all() and np.isfinite(x).all() and x.min() >= -1e-5 and x.max() <= 1.00001
    ):
        raise ValueError("Training requires finite unit-box coordinates and log-power conditions.")
    return np.clip(x, 0, 1), c


def fit_diffusion(
    X,
    c,
    Xval,
    cval,
    output_path,
    *,
    weights=None,
    seed=SEED,
    steps=3600,
    batch_size=512,
    device="auto",
    threads=3,
    max_epochs=None,
    patience=6,
    min_delta=0.0001,
    cosine_steps=None,
    on_validation=None,
):
    """Fit epsilon prediction; sample bins evenly in log power, apply optional row weights."""
    X, c = _arrays(X, c)
    Xval, cval = _arrays(Xval, cval)
    if max_epochs is not None:
        if min(max_epochs, patience, batch_size) < 1 or min_delta < 0:
            raise ValueError("Invalid epoch budget or early stopping settings.")
        steps = math.ceil(max_epochs * len(X) / batch_size)
    if X.shape[1] != Xval.shape[1] or min(steps, batch_size, threads) < 1:
        raise ValueError("Dimension, update count, batch size and thread count must be valid.")
    if len(np.unique(c)) < 2:
        raise ValueError("Conditional model needs more than one target value.")
    start = time.perf_counter()
    device = resolve(device)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    edges = np.linspace(float(c.min()), float(c.max()), 33)
    bins = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, 31)
    totals = np.bincount(bins, minlength=32)
    sampling_weights = 1.0 / totals[bins]
    if weights is not None:
        weights = np.asarray(weights, dtype=float).reshape(-1)
        if len(weights) != len(c) or not (np.isfinite(weights) & (weights > 0)).all():
            raise ValueError("Expected one finite positive weight per training row.")
        sampling_weights *= weights
    sampling_weights /= sampling_weights.sum()
    # Draw the full training sequence once on CPU; no repeated O(n) multinomial
    # setup and the same row order is available on CPU and GPU.
    xmean = torch.tensor(X.mean(axis=0), device=device)
    xstd = torch.tensor(X.std(axis=0).clip(0.01), device=device)
    cmean, cstd = float(c.mean()), max(float(c.std()), 1e-6)
    xt = (torch.tensor(X, device=device) - xmean) / xstd
    ct = torch.tensor((c - cmean) / cstd, device=device)
    sample_ids = rng.choice(len(X), size=(steps, batch_size), p=sampling_weights)
    sample_ids = torch.as_tensor(sample_ids, device=device)
    # Frozen validation panel and corruption draws, stratified by condition.
    vb = np.clip(np.searchsorted(edges, cval, side="right") - 1, 0, 31)
    val_rng = np.random.default_rng(seed + 100)
    positions = np.concatenate(
        [val_rng.choice(np.flatnonzero(vb == b), size=128) for b in np.unique(vb)]
    )
    xv = (torch.tensor(Xval[positions], device=device) - xmean) / xstd
    cv = torch.tensor((cval[positions] - cmean) / cstd, device=device)
    a = schedule(device)
    gt = torch.Generator(device=device).manual_seed(seed + 100)
    vt = torch.randint(TIMES, (len(xv),), generator=gt, device=device)
    veps = torch.randn(xv.shape, generator=gt, device=device)
    va = a[vt, None]
    vn = va.sqrt() * xv + (1 - va).sqrt() * veps
    net = Denoiser(X.shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    decay_steps = min(3600, steps) if max_epochs is not None else steps
    if cosine_steps is not None:
        if cosine_steps < 1:
            raise ValueError("Cosine decay duration must be positive.")
        decay_steps = cosine_steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=decay_steps, eta_min=0.00012
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    best, curve = math.inf, []
    reference, stale = math.inf, 0
    stop_requested = False
    for step in range(steps):
        idx = sample_ids[step]
        t = torch.randint(TIMES, (batch_size,), device=device, generator=gen)
        eps = torch.randn((batch_size, X.shape[1]), device=device, generator=gen)
        keep = (torch.rand((batch_size, 1), device=device, generator=gen) > 0.12).float()
        at = a[t, None]
        noisy = at.sqrt() * xt[idx] + (1 - at).sqrt() * eps
        loss = F.mse_loss(net(noisy, t, ct[idx], keep), eps)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        optimizer.step()
        if step < decay_steps:
            scheduler.step()
        if (step + 1) % 400 == 0 or step + 1 == steps:
            with torch.inference_mode():
                observed = net(vn, vt, cv, torch.ones((len(xv), 1), device=device))
                val = float(F.mse_loss(observed, veps).item())
            curve.append(dict(step=step + 1, validation_eps_mse=val))
            if val < best or on_validation is not None:
                saved = dict(
                    state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
                    dimension=X.shape[1],
                    xmean=xmean.cpu(),
                    xstd=xstd.cpu(),
                    cmean=cmean,
                    cstd=cstd,
                    cmin=float(c.min()),
                    cmax=float(c.max()),
                    best_step=step + 1,
                    seed=seed,
                    format_version=1,
                )
            if on_validation is not None:
                stop_requested = bool(on_validation(step + 1, val, saved))
            if val < best:
                best = val
                best_step = step + 1
                temp = path.with_suffix(path.suffix + ".tmp")
                torch.save(saved, temp)
                os.replace(temp, path)
            print(f"{path.name} update {step + 1}/{steps} val {val:.5f}", flush=True)
            if stop_requested:
                break
            if max_epochs is not None:
                if reference - val > min_delta:
                    reference, stale = val, 0
                else:
                    stale += 1
                if stale >= patience:
                    break
    metrics = dict(
        training_rows=len(X),
        validation_rows=len(Xval),
        validation_draws=len(xv),
        steps=step + 1,
        batch_size=batch_size,
        best_validation_eps_mse=best,
        best_step=best_step,
        chronological_validation=curve,
        seed=seed,
        device=str(device),
        torch_version=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        train_seconds=time.perf_counter() - start,
        input_dimension=X.shape[1],
        condition_range=[float(c.min()), float(c.max())],
        train_noise_steps=TIMES,
        sampling_steps=SAMPLING_STEPS,
        condition_dropout=0.12,
        guidance=1.3,
        balanced_log_power_bins=32,
        optional_row_weights=weights is not None,
        selection="minimum fixed-panel, condition-bin-balanced validation noise prediction MSE",
    )
    if max_epochs is not None:
        metrics.update(
            max_epochs=max_epochs,
            max_steps=steps,
            patience_checks=patience,
            min_delta=min_delta,
            stop_reason="patience" if stale >= patience else "budget",
        )
    if stop_requested:
        metrics["stop_reason"] = "validation_callback"
    path.with_suffix(".training.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


@lru_cache(maxsize=6)
def _checkpoint(path, modification, device):
    pack = torch.load(path, map_location=device, weights_only=True)
    if pack["format_version"] != 1:
        raise ValueError("Unrecognized diffusion checkpoint")
    net = Denoiser(pack["dimension"]).to(device)
    net.load_state_dict(pack["state_dict"])
    return net.eval(), pack, schedule(device)


@torch.inference_mode()
def sample_diffusion(path, log_pi, count, seed, *, device="auto", guidance=1.3):
    """Generate count unit-box designs for a scalar or per-row vector of log(Pi)."""
    path, device = Path(path).resolve(), resolve(device)
    net, info, a = _checkpoint(str(path), path.stat().st_mtime_ns, device)
    if count < 1 or not np.isfinite(guidance):
        raise ValueError("Positive count and finite guidance required.")
    conditions = np.broadcast_to(np.asarray(log_pi, dtype=float).reshape(-1), (count,))
    if not np.isfinite(conditions).all():
        raise ValueError("Conditions must be finite.")
    c = torch.tensor(
        (conditions - info["cmean"]) / info["cstd"], device=device, dtype=torch.float32
    )
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((count, info["dimension"]), device=device, generator=gen)
    keep = torch.cat(
        (torch.zeros((count, 1), device=device), torch.ones((count, 1), device=device))
    )
    double_c = torch.cat((c, c))
    times = np.rint(np.linspace(TIMES - 1, 0, SAMPLING_STEPS)).astype(int)
    lo, hi = -info["xmean"] / info["xstd"], (1 - info["xmean"]) / info["xstd"]
    for i, t in enumerate(times):
        tt = torch.full((2 * count,), int(t), device=device)
        unconditional, conditional = net(torch.cat((x, x)), tt, double_c, keep).chunk(2)
        eps = unconditional + guidance * (conditional - unconditional)
        clean = ((x - (1 - a[t]).sqrt() * eps) / a[t].sqrt()).clamp(lo, hi)
        if i == len(times) - 1:
            x = clean
        else:
            prev = a[times[i + 1]]
            x = prev.sqrt() * clean + (1 - prev).sqrt() * eps
    return (x * info["xstd"] + info["xmean"]).clamp(0, 1).cpu().numpy()
