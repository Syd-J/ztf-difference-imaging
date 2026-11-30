"""Stage 8b: evaluation against the public ZTF alert stream."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def sky_match(a_ra, a_dec, b_ra, b_dec, radius_arcsec=1.5):
    """Nearest-neighbour sky match (small-field tangent approximation)."""
    if len(a_ra) == 0 or len(b_ra) == 0:
        return np.full(len(a_ra), -1), np.full(len(a_ra), np.inf)
    dec0 = np.deg2rad(np.mean(np.r_[a_dec, b_dec]))
    A = np.c_[np.asarray(a_ra) * np.cos(dec0), a_dec] * 3600
    B = np.c_[np.asarray(b_ra) * np.cos(dec0), b_dec] * 3600
    d, j = cKDTree(B).query(A)
    j = np.where(d < radius_arcsec, j, -1)
    return j, d


def astrometric_offsets(ra1, dec1, ra2, dec2):
    """(dRA cos dec, dDec) in arcsec."""
    dra = (np.asarray(ra1) - np.asarray(ra2)) * np.cos(np.deg2rad(dec2)) * 3600
    ddec = (np.asarray(dec1) - np.asarray(dec2)) * 3600
    return dra, ddec


def robust_sigma(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


def precision_recall(cands, alerts, radius=1.5, real_drb=0.5):
    """Recall over ZTF alerts with drb > real_drb; precision = fraction of
    our candidates with any alert counterpart (a lower bound, since ZTF
    alert generation applies its own cuts)."""
    real = alerts[alerts.drb > real_drb]
    jr, _ = sky_match(real.ra.values, real.dec.values, cands.ra.values, cands.dec.values, radius)
    ja, _ = sky_match(cands.ra.values, cands.dec.values, alerts.ra.values, alerts.dec.values, radius)
    return dict(n_real_alerts=len(real), n_recovered=int((jr >= 0).sum()),
                recall=float((jr >= 0).mean()) if len(real) else np.nan,
                n_cands=len(cands), n_cands_matched=int((ja >= 0).sum()),
                precision=float((ja >= 0).mean()) if len(cands) else np.nan)
