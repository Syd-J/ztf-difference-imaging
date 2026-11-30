"""Shared helpers: candidate features and 21x21 cutouts (D/sigma, science, reference)."""
import numpy as np
from ztfdia.realbogus import compute_features

CUT = 10


def cutouts(res, c):
    if len(c) == 0:
        return np.zeros((0, 3, 2 * CUT + 1, 2 * CUT + 1), np.float32)
    ny, nx = res.D.shape
    ix = np.clip(np.round(c.x.values).astype(int), CUT, nx - CUT - 1)
    iy = np.clip(np.round(c.y.values).astype(int), CUT, ny - CUT - 1)
    off = np.arange(-CUT, CUT + 1)
    g = lambda a: a[(iy[:, None] + off)[:, :, None], (ix[:, None] + off)[:, None, :]]
    sd = np.sqrt(np.clip(res.var, 1e-6, None)) * res.info["snr_empirical_scale"]
    return np.stack([g(res.D / sd), g(res.sci_res), g(res.ref.data)], 1).astype(np.float32)


def features(res, c, ref):
    return compute_features(c, res.D, res.var, res.mask, res.psf, res.info["psf_fwhm_D"],
                            res.info["snr_empirical_scale"], ref.data, ref.bkg_rms,
                            ref.meta["cat"], ref.zp)
