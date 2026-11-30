"""Stage 2: background estimation.

The sky is estimated on a coarse mesh: in every box an order statistic
(sigma-clipped median, combined with the mean into SExtractor's mode
estimator) is computed, which is robust to contamination by stars.  The
mesh is median-filtered to suppress boxes dominated by bright objects
and interpolated back to full resolution with a bicubic spline.  This is
a separation of the low-frequency sky from the high-frequency signal.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RectBivariateSpline


def _blockify(a: np.ndarray, box: int):
    ny, nx = a.shape
    my, mx = -(-ny // box), -(-nx // box)
    pad = np.full((my * box, mx * box), np.nan, np.float32)
    pad[:ny, :nx] = a
    return pad.reshape(my, box, mx, box).transpose(0, 2, 1, 3).reshape(my, mx, box * box)


def mesh_statistics(data, mask=None, box=64, nsig=3.0, niter=4, min_frac=0.3):
    """Sigma-clipped (mode, rms) in each mesh box; NaN where too few pixels."""
    a = data.astype(np.float32).copy()
    if mask is not None:
        a[mask] = np.nan
    b = _blockify(a, box)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for _ in range(niter):
            med = np.nanmedian(b, axis=2, keepdims=True)
            std = np.nanstd(b, axis=2, keepdims=True)
            b = np.where(np.abs(b - med) > nsig * std, np.nan, b)
        med = np.nanmedian(b, axis=2)
        mean = np.nanmean(b, axis=2)
        std = np.nanstd(b, axis=2)
        nok = np.isfinite(b).sum(axis=2)
    # SExtractor mode estimator, falling back to the median in crowded boxes
    mode = np.where(np.abs(mean - med) / np.maximum(std, 1e-6) < 0.3,
                    2.5 * med - 1.5 * mean, med)
    bad = nok < min_frac * box * box
    mode[bad] = np.nan
    std[bad] = np.nan
    return mode, std


def _fill_nans(m):
    """Fill missing mesh boxes from their nearest valid neighbour."""
    if np.isfinite(m).all():
        return m
    if not np.isfinite(m).any():
        return np.zeros_like(m)
    idx = ndi.distance_transform_edt(~np.isfinite(m), return_distances=False,
                                     return_indices=True)
    return m[tuple(idx)]


def estimate_background(data, mask=None, box=64, filter_size=3):
    """Return (background, rms) maps at full resolution."""
    mode, std = mesh_statistics(data, mask, box=box)
    mode, std = _fill_nans(mode), _fill_nans(std)
    if filter_size > 1:
        mode = ndi.median_filter(mode, size=filter_size, mode="nearest")
        std = ndi.median_filter(std, size=filter_size, mode="nearest")
    ny, nx = data.shape
    yc = (np.arange(mode.shape[0]) + 0.5) * box - 0.5
    xc = (np.arange(mode.shape[1]) + 0.5) * box - 0.5
    k = min(3, mode.shape[0] - 1, mode.shape[1] - 1)
    yy, xx = np.arange(ny), np.arange(nx)
    bkg = RectBivariateSpline(yc, xc, mode, kx=k, ky=k)(yy, xx).astype(np.float32)
    rms = RectBivariateSpline(yc, xc, std, kx=1, ky=1)(yy, xx).astype(np.float32)
    return bkg, np.clip(rms, 1e-3, None)


def robust_std(a: np.ndarray) -> float:
    """1.4826 x median absolute deviation (Gaussian-equivalent sigma)."""
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan
    return float(1.4826 * np.median(np.abs(a - np.median(a))))
