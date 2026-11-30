"""Stage 7a: real-bogus classification.

Hand-engineered shape/intensity features are computed on small cutouts of
the difference image around every candidate, and two classifiers are
implemented from scratch in NumPy:

* L2-regularised logistic regression fitted by Newton's method (IRLS);
* gradient-boosted decision trees (logistic loss, histogram splits).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

FEATURES = ["abs_snr", "fwhm_ratio", "elong", "neg_frac", "dipole", "sharpness",
            "psf_chi2", "ref_sb", "log_dist_bright", "bright_mag", "dist_ref_src",
            "n_masked", "local_noise", "centroid_shift"]


def _stamps(img, x, y, h):
    ny, nx = img.shape
    ix = np.clip(np.round(x).astype(int), h, nx - h - 1)
    iy = np.clip(np.round(y).astype(int), h, ny - h - 1)
    off = np.arange(-h, h + 1)
    return img[(iy[:, None] + off)[:, :, None], (ix[:, None] + off)[:, None, :]], ix, iy


def compute_features(c: pd.DataFrame, D, var, mask, psf, psf_fwhm, escale,
                     ref_img, ref_rms, ref_cat, ref_zp, bright_mag=15.0):
    """Feature table (one row per candidate) for the classifier."""
    if len(c) == 0:
        return pd.DataFrame(columns=FEATURES)
    x, y, sgn = c.x.values, c.y.values, c.sign.values.astype(float)
    h = 6
    d, ix, iy = _stamps(D, x, y, h)
    d = d * sgn[:, None, None]
    sd = np.sqrt(np.clip(_stamps(var, x, y, h)[0], 1e-6, None)) * escale
    m, _, _ = _stamps(mask.astype(np.float32), x, y, h)
    off = np.arange(-h, h + 1)
    yy, xx = np.meshgrid(off, off, indexing="ij")
    dx = xx[None] - (x - ix)[:, None, None]
    dy = yy[None] - (y - iy)[:, None, None]
    r2 = dx ** 2 + dy ** 2
    sp = psf_fwhm / 2.3548
    w = np.exp(-r2 / (2 * sp * sp))
    dp = np.clip(d, 0, None) * w
    S = dp.sum((1, 2)) + 1e-9
    mxx = (dp * dx * dx).sum((1, 2)) / S
    myy = (dp * dy * dy).sum((1, 2)) / S
    mxy = (dp * dx * dy).sum((1, 2)) / S
    r2w = mxx + myy
    # Gaussian source of width s seen through a Gaussian window of width sp:
    # <r^2>_w = 2 s^2 sp^2 / (s^2 + sp^2)  ->  s^2 = r2w sp^2 / (2 sp^2 - r2w)
    s2 = r2w * sp * sp / np.clip(2 * sp * sp - r2w, 1e-3, None)
    t = np.sqrt(np.clip(((mxx - myy) / 2) ** 2 + mxy ** 2, 0, None))
    a2, b2 = (mxx + myy) / 2 + t, np.clip((mxx + myy) / 2 - t, 1e-4, None)
    inner = r2 <= 16
    neg = (d < -3 * sd) & inner
    pos_sum = np.where(inner, np.clip(d, 0, None), 0).sum((1, 2)) + 1e-9
    neg_sum = np.where(inner, np.clip(-d, 0, None), 0).sum((1, 2))
    # PSF-fit residual chi^2 within r <= 3 px (PSF centred on the integer pixel)
    hp = psf.shape[0] // 2
    P = psf[hp - h:hp + h + 1, hp - h:hp + h + 1]
    f = np.abs(c.flux.values)
    core = r2 <= 9
    chi2 = (((d - f[:, None, None] * P[None]) / sd) ** 2 * core).sum((1, 2)) / core.sum()
    ring = (r2 > 9) & (r2 <= 36)
    loc = np.array([np.std(z[rg]) for z, rg in zip(d / sd, np.broadcast_to(ring, d.shape))])
    # reference-image context
    rsb = ref_img[iy, ix] / np.clip(ref_rms[iy, ix], 1e-3, None)
    rc = ref_cat[ref_cat.flux > 0]
    rmag = ref_zp - 2.5 * np.log10(rc.flux.values)
    tree_all = cKDTree(np.c_[rc.xwin, rc.ywin])
    dist_src, _ = tree_all.query(np.c_[x, y])
    br = rmag < bright_mag
    if br.sum():
        tb = cKDTree(np.c_[rc.xwin.values[br], rc.ywin.values[br]])
        db, jb = tb.query(np.c_[x, y])
        bmag = rmag[br][jb]
    else:
        db, bmag = np.full(len(x), 999.0), np.full(len(x), 25.0)
    feat = pd.DataFrame(dict(
        abs_snr=np.abs(c.snr.values),
        fwhm_ratio=np.sqrt(np.clip(s2, 0, 100)) / sp,
        elong=np.sqrt(a2 / b2),
        neg_frac=neg.sum((1, 2)) / inner.sum(),
        dipole=neg_sum / pos_sum,
        sharpness=d[:, h, h] / (f * P[h, h] + 1e-9),
        psf_chi2=chi2,
        ref_sb=np.sign(rsb) * np.log10(1 + np.abs(rsb)),
        log_dist_bright=np.log10(1 + db),
        bright_mag=bmag,
        dist_ref_src=np.minimum(dist_src, 50.0),
        n_masked=m.sum((1, 2)),
        local_noise=loc,
        centroid_shift=np.hypot(c.x.values - c.xpk.values, c.y.values - c.ypk.values),
    ))
    return feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)


# ------------------------------------------------------------ classifiers
class Standardizer:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        return self

    def __call__(self, X):
        return (X - self.mu) / self.sd


class LogisticRegression:
    """L2-regularised logistic regression, Newton-Raphson / IRLS."""

    def __init__(self, l2=1e-2, niter=50):
        self.l2, self.niter = l2, niter

    def fit(self, X, y, w=None):
        self.std = Standardizer().fit(X)
        Z = np.c_[np.ones(len(X)), self.std(X)]
        w = np.ones(len(y)) if w is None else w
        beta = np.zeros(Z.shape[1])
        R = self.l2 * np.eye(Z.shape[1])
        R[0, 0] = 0
        for _ in range(self.niter):
            p = 1 / (1 + np.exp(-np.clip(Z @ beta, -30, 30)))
            g = Z.T @ (w * (p - y)) + R @ beta
            H = (Z * (w * p * (1 - p))[:, None]).T @ Z + R
            step = np.linalg.solve(H, g)
            beta -= step
            if np.abs(step).max() < 1e-8:
                break
        self.beta = beta
        return self

    def predict_proba(self, X):
        Z = np.c_[np.ones(len(X)), self.std(X)]
        return 1 / (1 + np.exp(-np.clip(Z @ self.beta, -30, 30)))


class _Tree:
    """Depth-limited regression tree on pre-binned features (Newton leaves)."""

    def __init__(self, depth, min_leaf, lam):
        self.depth, self.min_leaf, self.lam = depth, min_leaf, lam

    def fit(self, B, g, hss, nbins):
        self.nodes = []
        self._grow(B, g, hss, np.arange(len(g)), 0, nbins)
        return self

    def _leaf(self, g, h):
        return -g.sum() / (h.sum() + self.lam)

    def _grow(self, B, g, h, idx, d, nbins):
        nid = len(self.nodes)
        self.nodes.append(None)
        G, H = g[idx].sum(), h[idx].sum()
        if d == self.depth or len(idx) < 2 * self.min_leaf:
            self.nodes[nid] = ("leaf", self._leaf(g[idx], h[idx]))
            return nid
        best = (0.0, None, None)
        base = G * G / (H + self.lam)
        for f in range(B.shape[1]):
            gb = np.bincount(B[idx, f], weights=g[idx], minlength=nbins)
            hb = np.bincount(B[idx, f], weights=h[idx], minlength=nbins)
            nb = np.bincount(B[idx, f], minlength=nbins)
            GL, HL, NL = np.cumsum(gb)[:-1], np.cumsum(hb)[:-1], np.cumsum(nb)[:-1]
            GR, HR, NR = G - GL, H - HL, len(idx) - NL
            gain = GL ** 2 / (HL + self.lam) + GR ** 2 / (HR + self.lam) - base
            gain[(NL < self.min_leaf) | (NR < self.min_leaf)] = -np.inf
            k = int(np.argmax(gain))
            if gain[k] > best[0]:
                best = (gain[k], f, k)
        if best[1] is None:
            self.nodes[nid] = ("leaf", self._leaf(g[idx], h[idx]))
            return nid
        f, k = best[1], best[2]
        left = idx[B[idx, f] <= k]
        right = idx[B[idx, f] > k]
        l = self._grow(B, g, h, left, d + 1, nbins)
        r = self._grow(B, g, h, right, d + 1, nbins)
        self.nodes[nid] = ("split", f, k, l, r)
        return nid

    def predict(self, B):
        out = np.empty(len(B))
        for i, row in enumerate(B):
            n = self.nodes[0]
            while n[0] == "split":
                n = self.nodes[n[3]] if row[n[1]] <= n[2] else self.nodes[n[4]]
            out[i] = n[1]
        return out


class GradientBoostedTrees:
    """Gradient boosting with logistic loss (second-order / Newton steps)."""

    def __init__(self, n_trees=150, depth=3, lr=0.1, nbins=32, min_leaf=10, lam=1.0):
        self.n_trees, self.depth, self.lr = n_trees, depth, lr
        self.nbins, self.min_leaf, self.lam = nbins, min_leaf, lam

    def _bin(self, X):
        return np.stack([np.searchsorted(self.edges[f], X[:, f]) for f in range(X.shape[1])], 1)

    def fit(self, X, y, w=None):
        qs = np.linspace(0, 1, self.nbins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, f], qs)) for f in range(X.shape[1])]
        B = self._bin(X)
        w = np.ones(len(y)) if w is None else w
        p0 = np.clip(np.average(y, weights=w), 1e-3, 1 - 1e-3)
        self.f0 = np.log(p0 / (1 - p0))
        F = np.full(len(y), self.f0)
        self.trees = []
        for _ in range(self.n_trees):
            p = 1 / (1 + np.exp(-F))
            g, h = w * (p - y), w * p * (1 - p)
            t = _Tree(self.depth, self.min_leaf, self.lam).fit(B, g, h, self.nbins)
            F += self.lr * t.predict(B)
            self.trees.append(t)
        # split-gain style importance: how often each feature is used
        self.importance = np.zeros(X.shape[1])
        for t in self.trees:
            for n in t.nodes:
                if n[0] == "split":
                    self.importance[n[1]] += 1
        self.importance /= self.importance.sum()
        return self

    def predict_proba(self, X):
        B = self._bin(X)
        F = np.full(len(X), self.f0)
        for t in self.trees:
            F += self.lr * t.predict(B)
        return 1 / (1 + np.exp(-F))


def roc_curve(y, s):
    o = np.argsort(-s)
    y = np.asarray(y)[o]
    tp = np.cumsum(y) / max(y.sum(), 1)
    fp = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return np.r_[0, fp], np.r_[0, tp]


def auc(y, s):
    fp, tp = roc_curve(y, s)
    return float(np.trapezoid(tp, fp))
