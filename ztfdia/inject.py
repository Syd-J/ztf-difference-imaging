"""Stage 8a: synthetic source injection.

Point sources of known magnitude are planted into the *raw* science pixels
(before any processing), drawn from the empirical science PSF at random
sub-pixel positions, with Poisson noise on the injected electrons.  The
full chain (masking, CR rejection, background, registration, resampling,
PSF matching, matched filtering) is then re-run, and the recovered
fraction versus magnitude gives the detection-efficiency curve.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .psf import fourier_shift


def make_injection_table(shape, n, mag_range=(17.0, 22.5), rng=None,
                         min_sep=15.0, border=40, avoid_xy=None, avoid_r=6.0):
    rng = rng or np.random.default_rng()
    ny, nx = shape
    xs, ys = [], []
    pts = np.empty((0, 2))
    tries = 0
    while len(xs) < n and tries < 50 * n:
        tries += 1
        x, y = rng.uniform(border, nx - border), rng.uniform(border, ny - border)
        if pts.size and np.min(np.hypot(pts[:, 0] - x, pts[:, 1] - y)) < min_sep:
            continue
        if avoid_xy is not None and len(avoid_xy) and \
                np.min(np.hypot(avoid_xy[:, 0] - x, avoid_xy[:, 1] - y)) < avoid_r:
            continue
        xs.append(x)
        ys.append(y)
        pts = np.c_[xs, ys]
    mags = rng.uniform(*mag_range, size=len(xs))
    return pd.DataFrame(dict(x_sci=xs, y_sci=ys, mag_in=mags))


def make_injector(table: pd.DataFrame, psf: np.ndarray, zp: float, gain: float, seed=0):
    """Return f(data, frame) -> data with PSF-shaped sources added (DN)."""
    rng = np.random.default_rng(seed)
    h = psf.shape[0] // 2

    def inject(data, frame):
        out = data.astype(np.float32).copy()
        ny, nx = out.shape
        for x, y, m in zip(table.x_sci, table.y_sci, table.mag_in):
            ix, iy = int(round(x)), int(round(y))
            if ix < h or iy < h or ix >= nx - h or iy >= ny - h:
                continue
            P = np.clip(fourier_shift(psf, x - ix, y - iy), 0, None)
            P /= P.sum()
            flux = 10 ** (-0.4 * (m - zp))                      # DN
            elec = rng.poisson(np.clip(flux * gain * P, 0, None)) / gain
            out[iy - h:iy + h + 1, ix - h:ix + h + 1] += elec.astype(np.float32)
        return out
    return inject


def completeness_model(m, eps0, m50, w):
    """Logistic detection-efficiency curve."""
    return eps0 / (1.0 + np.exp((m - m50) / w))


def fit_completeness(mag, found, bins=None):
    """Binned efficiency and a least-squares logistic fit -> (table, (eps0, m50, w))."""
    from scipy.optimize import curve_fit
    mag, found = np.asarray(mag), np.asarray(found, float)
    bins = np.arange(17.0, 23.01, 0.25) if bins is None else bins
    idx = np.digitize(mag, bins) - 1
    rows = []
    for i in range(len(bins) - 1):
        s = idx == i
        if s.sum():
            k, n = found[s].sum(), s.sum()
            rows.append((0.5 * (bins[i] + bins[i + 1]), k / n, n,
                         np.sqrt(max(k / n * (1 - k / n), 1 / n) / n)))
    tab = pd.DataFrame(rows, columns=["mag", "eff", "n", "err"])
    try:
        p, _ = curve_fit(completeness_model, tab.mag, tab.eff, p0=(1.0, 20.5, 0.3),
                         sigma=np.clip(tab.err, 0.02, None),
                         bounds=([0.3, 15, 0.02], [1.05, 24, 3]))
    except Exception:  # noqa: BLE001
        p = (np.nan, np.nan, np.nan)
    return tab, tuple(float(v) for v in p)
