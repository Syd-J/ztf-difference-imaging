"""Stage 1: preprocessing.

* saturation / defect masking, grown by morphological dilation
* cosmic-ray rejection by Laplacian edge detection (van Dokkum 2001,
  "L.A.Cosmic"), implemented directly from the paper
* per-pixel variance model from the CCD noise equation
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import ndimage as ndi


def disk(radius: int) -> np.ndarray:
    """Binary disk structuring element."""
    r = int(radius)
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Morphological dilation of a binary mask by a disk of given radius."""
    if radius <= 0:
        return mask.copy()
    return ndi.binary_dilation(mask, structure=disk(radius))


def saturation_mask(data: np.ndarray, saturate: float, frac: float = 0.9,
                    grow: int = 3) -> np.ndarray:
    """Pixels at or near saturation, grown to cover bleed/non-linear wings."""
    m = ~np.isfinite(data) | (data >= frac * saturate)
    return dilate(m, grow)


# -------------------------------------------------------------- L.A.Cosmic
_LAPLACE = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)


def _subsample2(a):
    return np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)


def _rebin2(a):
    ny, nx = a.shape
    return a.reshape(ny // 2, 2, nx // 2, 2).mean(axis=(1, 3))


def lacosmic(data: np.ndarray, gain: float, readnoise: float,
             sigclip: float = 5.0, sigfrac: float = 0.3, objlim: float = 4.0,
             niter: int = 2, mask: np.ndarray | None = None):
    """Cosmic-ray detection by Laplacian edge detection (van Dokkum 2001).

    Parameters follow the paper: ``sigclip`` is the detection limit on the
    noise-normalised Laplacian S', ``sigfrac`` the fractional limit for
    neighbouring pixels, ``objlim`` the contrast limit of the Laplacian over
    the fine-structure image (protects compact stars).

    Returns (cleaned_image, cr_mask).  Data in DN, gain in e-/DN,
    readnoise in e-.
    """
    img = np.nan_to_num(data.astype(np.float32), nan=float(np.nanmedian(data)))
    crmask = np.zeros(img.shape, bool)
    bad = np.zeros(img.shape, bool) if mask is None else mask.copy()
    for _ in range(niter):
        # 1) Laplacian of the 2x subsampled image; keep positive part only
        lap = ndi.convolve(_subsample2(img), _LAPLACE, mode="nearest")
        lplus = _rebin2(np.clip(lap, 0, None))
        # 2) noise model and significance image S, smooth structure removed
        med5 = ndi.median_filter(img, size=5, mode="nearest")
        noise = np.sqrt(np.clip(med5, 1e-3, None) * gain + readnoise ** 2) / gain
        # calibrate the noise model against the measured pixel scatter
        # (flat-fielding and gain errors make the CCD equation optimistic)
        resid = (img - med5)[~bad]
        emp = 1.4826 * np.median(np.abs(resid - np.median(resid))) / 0.88
        noise *= max(1.0, emp / float(np.median(noise[~bad])))
        s = lplus / (2.0 * noise)
        sprime = s - ndi.median_filter(s, size=5, mode="nearest")
        # 3) fine-structure image: separates sharp CRs from (undersampled) stars
        m3 = ndi.median_filter(img, size=3, mode="nearest")
        fine = m3 - ndi.median_filter(m3, size=7, mode="nearest")
        fine = np.clip(fine, 0.01, None)
        cand = (sprime > sigclip) & ((lplus / fine) > objlim) & ~bad
        # 4) grow into neighbours that are also significant
        grown = ndi.binary_dilation(cand, structure=np.ones((3, 3), bool))
        grown &= sprime > sigclip
        grown = ndi.binary_dilation(grown, structure=np.ones((3, 3), bool))
        grown &= sprime > sigfrac * sigclip
        new = grown & ~crmask
        if not new.any():
            break
        crmask |= grown
        # 5) replace CR pixels by the median of their clean neighbours
        tmp = img.copy()
        tmp[crmask] = np.nan
        ys, xs = np.nonzero(crmask)
        ny, nx = img.shape
        vals = np.empty((ys.size, 25), np.float32)
        k = 0
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                vals[:, k] = tmp[np.clip(ys + dy, 0, ny - 1), np.clip(xs + dx, 0, nx - 1)]
                k += 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fill = np.nanmedian(vals, axis=1) if ys.size else vals[:, 0]
        img[ys, xs] = np.where(np.isfinite(fill), fill, med5[ys, xs])
    return img, crmask


# -------------------------------------------------------------- noise model
def variance_from_ccd(data_with_sky: np.ndarray, gain: float,
                      readnoise_e: float, nframes: int = 1) -> np.ndarray:
    """CCD noise equation in DN^2: Poisson (sky+source) plus read noise."""
    s = np.clip(np.nan_to_num(data_with_sky, nan=0.0), 0, None)
    return (s / gain + nframes * (readnoise_e / gain) ** 2).astype(np.float32)
