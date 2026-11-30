"""Stage 7b: coarse, image-domain categorisation of real candidates.

Only evidence available in an image pair (plus an optional second
exposure from the same night) is used:
  * residual sign          -> brightened / dimmed
  * morphology             -> trailed (elongated streak)
  * reference counterpart  -> point source (variable star?) / on extended
                              emission (host galaxy) / none (hostless)
  * same-night companion   -> stationary / moving
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def reference_context(c, ref_img, ref_rms, ref_cat, ref_fwhm, match_px=1.5):
    """Point-like counterpart in the reference? On extended emission?"""
    rc = ref_cat
    t = cKDTree(np.c_[rc.xwin, rc.ywin])
    d, j = t.query(np.c_[c.x, c.y])
    has = d < match_px
    pointlike = has & (np.abs(rc.fwhm.values[j] / ref_fwhm - 1) < 0.4) & \
        (rc.b.values[j] / rc.a.values[j] > 0.6)
    # extended emission: surface brightness of the reference after removing
    # point sources with a 7x7 median filter, then smoothing
    sm = ndi.gaussian_filter(ndi.median_filter(ref_img, size=7), 4)
    ix = np.clip(np.round(c.x).astype(int), 0, ref_img.shape[1] - 1)
    iy = np.clip(np.round(c.y).astype(int), 0, ref_img.shape[0] - 1)
    ext = sm[iy, ix] > 3 * ref_rms[iy, ix] / 4.0
    return has, pointlike, ext


def same_night_motion(c, other, r_stat=1.0, r_move=40.0):
    """Compare with a companion exposure taken minutes later (another filter
    of the same scan, or a second visit).  A counterpart within r_stat
    arcsec -> stationary; nearest counterpart between r_stat and r_move
    (displaced) -> moving; nothing -> unknown (could be faint in that band)."""
    if other is None or len(other) == 0:
        return np.full(len(c), "unknown", dtype=object)
    cosd = np.cos(np.deg2rad(c.dec.mean()))
    t = cKDTree(np.c_[other.ra * cosd, other.dec] * 3600)
    d, _ = t.query(np.c_[c.ra * cosd, c.dec] * 3600)
    return np.where(d < r_stat, "stationary", np.where(d < r_move, "moving", "unknown"))


def categorize(c, feats, ref_img, ref_rms, ref_cat, ref_fwhm, companion=None, **motion_kw):
    has, pointlike, ext = reference_context(c, ref_img, ref_rms, ref_cat, ref_fwhm)
    motion = same_night_motion(c, companion, **motion_kw)
    # a moving object has no reference counterpart; stars seen in both bands stay stationary
    motion = np.where((motion == "moving") & has, "unknown", motion)
    trailed = (feats.elong.values > 2.2) & (feats.fwhm_ratio.values > 1.4)
    out = []
    for i in range(len(c)):
        sign = "brightened" if c.sign.iloc[i] > 0 else "dimmed"
        if trailed[i]:
            host = "trailed"
        elif pointlike[i]:
            host = "stellar-counterpart"
        elif ext[i] or has[i]:
            host = "on-galaxy"
        else:
            host = "hostless"
        out.append((sign, host, motion[i]))
    df = pd.DataFrame(out, columns=["change", "context", "motion"], index=c.index)
    lab = []
    for s, hst, mo in df.itertuples(index=False):
        if mo == "moving" or hst == "trailed":
            lab.append("moving-object")
        elif s == "dimmed" or hst == "stellar-counterpart":
            lab.append("variable-star" if hst == "stellar-counterpart" else "dimming-source")
        elif hst == "on-galaxy":
            lab.append("host-associated-transient")
        else:
            lab.append("hostless-transient")
    df["category"] = lab
    return df
