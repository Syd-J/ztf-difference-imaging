"""Stage 6: difference image, matched-filter detection and localisation.

For a point source of flux f at x0 in white Gaussian noise, the
log-likelihood ratio is maximised by correlating the data with the PSF:

    f_hat(x0) = sum_x P(x - x0) D(x) / s^2(x)  /  sum_x P^2(x - x0) / s^2(x)
    SNR(x0)   = sum_x P D / s^2  /  sqrt( sum_x P^2 / s^2 )

i.e. the matched filter.  Because resampling and convolution correlate the
noise, the SNR map is finally renormalised by its empirically measured
robust standard deviation, and candidates are peaks above n sigma.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from .background import robust_std
from .detect import windowed_centroid
from .preprocess import dilate


def matched_filter_snr(D, var, psf, mask=None, renormalise=True):
    """Return (snr_map, flux_map, flux_err_map, empirical_scale)."""
    Dz = np.where(mask, 0.0, D).astype(np.float32) if mask is not None else D.astype(np.float32)
    iv = np.where(mask, 0.0, 1.0 / np.clip(var, 1e-6, None)).astype(np.float32) \
        if mask is not None else (1.0 / np.clip(var, 1e-6, None)).astype(np.float32)
    P = psf[::-1, ::-1].astype(np.float32)                  # correlation = convolution with flipped PSF
    num = fftconvolve(Dz * iv, P, mode="same")
    den = fftconvolve(iv, (P ** 2), mode="same")
    den = np.clip(den, 1e-12, None)
    flux = num / den
    ferr = 1.0 / np.sqrt(den)
    snr = flux / ferr
    scale = 1.0
    if renormalise:
        m = (mask if mask is not None else np.zeros(D.shape, bool))
        m = dilate(m, psf.shape[0] // 2) | (den <= 1e-10)
        sample = snr[~m][::7]
        scale = robust_std(sample)
        snr = snr / scale
        ferr = ferr * scale
    if mask is not None:
        snr[mask] = 0.0
    return snr.astype(np.float32), flux.astype(np.float32), ferr.astype(np.float32), float(scale)


def find_peaks(snr, threshold=5.0, size=5, mask=None, border=10):
    """Local maxima of |snr| above threshold; returns DataFrame (x, y, snr, sign)."""
    out = []
    for sign in (+1, -1):
        s = sign * snr
        mx = ndi.maximum_filter(s, size=size, mode="constant")
        pk = (s == mx) & (s > threshold)
        if mask is not None:
            pk &= ~mask
        pk[:border] = pk[-border:] = False
        pk[:, :border] = pk[:, -border:] = False
        y, x = np.nonzero(pk)
        out.append(pd.DataFrame(dict(xpk=x, ypk=y, snr=snr[y, x], sign=sign)))
    df = pd.concat(out, ignore_index=True)
    return df


def psf_photometry(D, var, psf, x, y, escale=1.0):
    """Weighted least-squares PSF flux with the PSF shifted to (x, y)."""
    from .psf import fourier_shift
    h = psf.shape[0] // 2
    ny, nx = D.shape
    f = np.full(len(x), np.nan)
    e = np.full(len(x), np.nan)
    for i, (xi, yi) in enumerate(zip(x, y)):
        ix, iy = int(round(xi)), int(round(yi))
        if ix < h or iy < h or ix >= nx - h or iy >= ny - h:
            continue
        P = fourier_shift(psf, xi - ix, yi - iy)
        d = D[iy - h:iy + h + 1, ix - h:ix + h + 1]
        w = 1.0 / np.clip(var[iy - h:iy + h + 1, ix - h:ix + h + 1], 1e-6, None)
        den = (P * P * w).sum()
        f[i] = (P * d * w).sum() / den
        e[i] = escale / np.sqrt(den)
    return f, e


def measure_candidates(peaks, D, var, psf, psf_fwhm, wcs, zp, escale=1.0):
    """Windowed centroid, sub-pixel PSF photometry and sky position of each peak."""
    if len(peaks) == 0:
        return peaks.assign(x=[], y=[], ra=[], dec=[], flux=[], flux_err=[], mag=[], mag_err=[])
    c = peaks.copy()
    sig = psf_fwhm / 2.3548
    xw = np.empty(len(c))
    yw = np.empty(len(c))
    for sign in (+1, -1):
        m = (c.sign == sign).values
        if m.any():
            xw[m], yw[m] = windowed_centroid(sign * D, c.xpk.values[m].astype(float),
                                             c.ypk.values[m].astype(float), sig, half=5)
    # guard against runaway centroids (fall back to the peak)
    bad = np.hypot(xw - c.xpk, yw - c.ypk) > 2.0
    xw[bad], yw[bad] = c.xpk.values[bad], c.ypk.values[bad]
    c["x"], c["y"] = xw, yw
    sky = wcs.pixel_to_world(xw, yw)
    c["ra"], c["dec"] = sky.ra.deg, sky.dec.deg
    c["flux"], c["flux_err"] = psf_photometry(D, var, psf, xw, yw, escale)
    af = np.abs(c.flux.values)
    c["mag"] = zp - 2.5 * np.log10(np.clip(af, 1e-6, None))
    c["mag_err"] = 1.0857 * c.flux_err.values / np.clip(af, 1e-6, None)
    return c.reset_index(drop=True)
