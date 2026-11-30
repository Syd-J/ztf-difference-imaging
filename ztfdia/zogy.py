"""ZOGY proper image subtraction (Zackay, Ofek & Gal-Yam 2016), eqs. 13-25.

In Fourier space (hats), with new image N, reference R, PSFs P_n, P_r,
background noise sigma_n, sigma_r and flux zero-points F_n, F_r:

    D_hat  = (F_r P_r N_hat - F_n P_n R_hat) / sqrt(s_n^2 F_r^2 |P_r|^2 + s_r^2 F_n^2 |P_n|^2)
    F_D    = F_r F_n / sqrt(s_n^2 F_r^2 + s_r^2 F_n^2)
    P_D    = F_r F_n P_r P_n / (F_D sqrt(...))
    S_hat  = F_D D_hat conj(P_D)

D has white noise; S is the optimal point-source detection statistic.
We normalise S by its empirical robust scatter to obtain S_corr
(background-noise-only approximation of the paper's eq. 25).
"""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft

from .background import robust_std
from .preprocess import dilate


def _pad_psf(P, shape):
    Z = np.zeros(shape, np.float32)
    h, w = P.shape
    Z[:h, :w] = P
    return np.roll(Z, (-(h // 2), -(w // 2)), axis=(0, 1))


def zogy(N, R, Pn, Pr, sn, sr, Fn=1.0, Fr=1.0, mask=None, psf_half=12):
    shape = N.shape
    N = np.where(mask, 0, N).astype(np.float32) if mask is not None else N.astype(np.float32)
    R = np.where(mask, 0, R).astype(np.float32) if mask is not None else R.astype(np.float32)
    Nh = sfft.rfft2(N)
    Rh = sfft.rfft2(R)
    Pnh = sfft.rfft2(_pad_psf(Pn, shape))
    Prh = sfft.rfft2(_pad_psf(Pr, shape))
    den = np.sqrt(sn ** 2 * Fr ** 2 * np.abs(Prh) ** 2 + sr ** 2 * Fn ** 2 * np.abs(Pnh) ** 2) + 1e-12
    Dh = (Fr * Prh * Nh - Fn * Pnh * Rh) / den
    del Nh, Rh
    FD = Fr * Fn / np.sqrt(sn ** 2 * Fr ** 2 + sr ** 2 * Fn ** 2)
    PDh = Fr * Fn * Prh * Pnh / (FD * den)
    Sh = FD * Dh * np.conj(PDh)
    D = sfft.irfft2(Dh, s=shape).astype(np.float32)
    S = sfft.irfft2(Sh, s=shape).astype(np.float32)
    PD = np.fft.fftshift(sfft.irfft2(PDh, s=shape))
    cy, cx = shape[0] // 2, shape[1] // 2
    PD = PD[cy - psf_half:cy + psf_half + 1, cx - psf_half:cx + psf_half + 1]
    m = dilate(mask, psf_half) if mask is not None else np.zeros(shape, bool)
    Scorr = S / robust_std(S[~m][::7])
    Scorr[m] = 0
    return dict(D=D, S=S, Scorr=Scorr.astype(np.float32), PD=PD / PD.sum(), FD=FD)
