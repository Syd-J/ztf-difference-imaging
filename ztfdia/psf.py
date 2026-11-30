"""Empirical PSF (ePSF) built by stacking isolated stars.

Each selected star is cut out, normalised to unit flux, shifted to a
common sub-pixel centre with a Fourier phase ramp (the shift theorem),
and the stack is median-combined.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def fourier_shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift an image by (dx, dy) pixels using the Fourier shift theorem."""
    ny, nx = img.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    ph = np.exp(-2j * np.pi * (kx * dx + ky * dy))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * ph))


def select_psf_stars(cat: pd.DataFrame, shape, half: int, snr_min=30.0,
                     iso_radius=None, nmax=300) -> pd.DataFrame:
    """Bright, unsaturated, unmasked, isolated, star-like sources."""
    if len(cat) == 0:
        return cat
    iso_radius = iso_radius or 2.5 * half
    c = cat[(~cat.flag_sat) & (~cat.flag_mask) & (cat.snr > snr_min)].copy()
    ny, nx = shape
    c = c[(c.xwin > half + 2) & (c.xwin < nx - half - 3) &
          (c.ywin > half + 2) & (c.ywin < ny - half - 3)]
    if len(c) == 0:
        return c
    # isolation: no neighbour brighter than 2% of the star within iso_radius
    tree = cKDTree(np.c_[cat.xwin, cat.ywin])
    fl = cat.flux.values
    ok = []
    for (xi, yi, fi), nb in zip(c[["xwin", "ywin", "flux"]].values,
                                tree.query_ball_point(np.c_[c.xwin, c.ywin], iso_radius)):
        ok.append(int(np.sum(fl[nb] > 0.02 * fi)) == 1)
    c = c[np.array(ok, bool)]
    # stellarity: FWHM near the mode of the bright population, round
    if len(c) > 10:
        f0 = np.median(c.fwhm)
        c = c[(np.abs(c.fwhm - f0) < 0.35 * f0) & (c.b / c.a > 0.7)]
    return c.sort_values("snr", ascending=False).head(nmax)


def cutout(image, x, y, half):
    ix, iy = int(round(x)), int(round(y))
    return image[iy - half:iy + half + 1, ix - half:ix + half + 1], x - ix, y - iy


def build_epsf(image, stars: pd.DataFrame, half: int = 12, mask=None):
    """Median-stacked, flux-normalised, centred empirical PSF (sums to 1)."""
    stack = []
    for x, y in zip(stars.xwin, stars.ywin):
        st, dx, dy = cutout(image, x, y, half)
        if st.shape != (2 * half + 1, 2 * half + 1) or not np.isfinite(st).all():
            continue
        if mask is not None:
            m, _, _ = cutout(mask, x, y, half)
            if m.any():
                continue
        st = fourier_shift(st.astype(np.float64), -dx, -dy)
        f = st.sum()
        if f <= 0:
            continue
        stack.append(st / f)
    if len(stack) < 3:
        raise RuntimeError("too few PSF stars")
    p = np.median(np.array(stack), axis=0)
    # remove residual pedestal from the outer annulus, then renormalise
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    r = np.hypot(xx, yy)
    p -= np.median(p[r > half - 2])
    p[r > half] = 0
    p = np.clip(p, 0, None)
    return p / p.sum(), len(stack)


def psf_fwhm(p: np.ndarray) -> float:
    """FWHM of the PSF core from a pixel-integrated circular Gaussian fit.

    The model integrates the Gaussian over each pixel with error functions,
    which matters for undersampled PSFs (FWHM ~ 1.5 px).  The amplitude is
    solved in closed form for every trial width and the width minimising
    chi^2 inside r < 4 px is refined by a 1-D golden-section search.
    """
    from scipy.special import erf
    from scipy.optimize import minimize_scalar
    h = p.shape[0] // 2
    ax = np.arange(-h, h + 1)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    core = np.hypot(xx, yy) < 4

    def model(s):
        e = lambda t: 0.5 * (erf((t + 0.5) / (np.sqrt(2) * s)) - erf((t - 0.5) / (np.sqrt(2) * s)))
        return np.outer(e(ax), e(ax))

    def chi2(s):
        m = model(s)[core]
        d = p[core]
        a = (m * d).sum() / (m * m).sum()
        return ((d - a * m) ** 2).sum()
    res = minimize_scalar(chi2, bounds=(0.2, 6.0), method="bounded")
    return float(2.3548 * res.x)
