"""Stage 4: registration.

1. coarse translation from Fourier-domain phase correlation;
2. nearest-neighbour matching of detected stars;
3. least-squares fit of a geometric transform (affine, or a low-order
   polynomial to absorb optical distortion) with iterative clipping;
4. resampling of the science image onto the reference grid by inverse
   mapping with a chosen interpolation kernel (nearest, bilinear,
   bicubic, Lanczos-3), propagating mask and variance.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


# ------------------------------------------------------- phase correlation
def _bin(a, f):
    ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:ny, :nx].reshape(ny // f, f, nx // f, f).mean(axis=(1, 3))


def phase_correlation(a: np.ndarray, b: np.ndarray, binning: int = 4):
    """Translation (dx, dy) such that b(x) ~ a(x - d), from the normalised
    cross-power spectrum; sub-pixel peak by parabolic interpolation."""
    ny = min(a.shape[0], b.shape[0])
    nx = min(a.shape[1], b.shape[1])
    A = _bin(np.nan_to_num(a[:ny, :nx]), binning)
    B = _bin(np.nan_to_num(b[:ny, :nx]), binning)

    def prep(z):
        z = z - np.median(z)
        z = np.clip(z, 0, np.percentile(z, 99.5))       # tame bright stars
        w = np.outer(np.hanning(z.shape[0]), np.hanning(z.shape[1]))
        return z * w
    FA, FB = np.fft.fft2(prep(A)), np.fft.fft2(prep(B))
    R = FB * np.conj(FA)
    R /= np.abs(R) + 1e-12
    c = np.real(np.fft.ifft2(R))
    py, px = np.unravel_index(np.argmax(c), c.shape)

    def parab(cm, c0, cp):
        d = cm - 2 * c0 + cp
        return 0.0 if d == 0 else 0.5 * (cm - cp) / d
    sy = parab(c[(py - 1) % c.shape[0], px], c[py, px], c[(py + 1) % c.shape[0], px])
    sx = parab(c[py, (px - 1) % c.shape[1]], c[py, px], c[py, (px + 1) % c.shape[1]])
    dy = py + sy
    dx = px + sx
    if dy > c.shape[0] / 2:
        dy -= c.shape[0]
    if dx > c.shape[1] / 2:
        dx -= c.shape[1]
    return dx * binning, dy * binning, float(c.max())


# --------------------------------------------------------- star matching
def match_points(xy_a, xy_b, radius=3.0, mutual=True):
    """Indices (ia, ib) of nearest-neighbour pairs within ``radius``."""
    tb = cKDTree(xy_b)
    d, ib = tb.query(xy_a, distance_upper_bound=radius)
    ok = np.isfinite(d)
    ia = np.flatnonzero(ok)
    ib = ib[ok]
    if mutual and ia.size:
        ta = cKDTree(xy_a)
        _, back = ta.query(xy_b[ib])
        keep = back == ia
        ia, ib = ia[keep], ib[keep]
    return ia, ib


# -------------------------------------------------------- transform model
class PolyTransform:
    """2-D polynomial mapping (x, y) -> (u, v) of total degree ``order``.

    order=1 is the general affine transform.  Coordinates are normalised
    to [-1, 1] for conditioning.
    """

    def __init__(self, order=1, center=(0.0, 0.0), scale=1.0):
        self.order = order
        self.center = np.asarray(center, float)
        self.scale = float(scale)
        self.cu = self.cv = None

    def _terms(self, x, y):
        xn = (np.asarray(x, float) - self.center[0]) / self.scale
        yn = (np.asarray(y, float) - self.center[1]) / self.scale
        return np.stack([xn ** i * yn ** (k - i) for k in range(self.order + 1)
                         for i in range(k, -1, -1)], axis=-1)

    def fit(self, x, y, u, v, w=None):
        A = self._terms(x, y)
        if w is not None:
            sw = np.sqrt(w)[:, None]
            A, u, v = A * sw, u * sw[:, 0], v * sw[:, 0]
        self.cu = np.linalg.lstsq(A, u, rcond=None)[0]
        self.cv = np.linalg.lstsq(A, v, rcond=None)[0]
        return self

    def __call__(self, x, y):
        T = self._terms(x, y)
        return T @ self.cu, T @ self.cv

    def jacobian_det(self, x, y, eps=0.5):
        u1, v1 = self(x + eps, y)
        u0, v0 = self(x - eps, y)
        u3, v3 = self(x, y + eps)
        u2, v2 = self(x, y - eps)
        return ((u1 - u0) * (v3 - v2) - (u3 - u2) * (v1 - v0)) / (4 * eps * eps)

    @property
    def nparams(self):
        return 2 * (self.order + 1) * (self.order + 2) // 2


def fit_transform(xy_src, xy_dst, order=1, nsig=3.0, niter=5, center=None, scale=None):
    """Robust LSQ fit dst = T(src) with iterative sigma clipping.

    Returns (transform, inlier_mask, rms_residual_pixels)."""
    center = center if center is not None else xy_src.mean(axis=0)
    scale = scale or float(np.ptp(xy_src, axis=0).max() / 2)
    keep = np.ones(len(xy_src), bool)
    T = PolyTransform(order, center, scale)
    for _ in range(niter):
        T.fit(xy_src[keep, 0], xy_src[keep, 1], xy_dst[keep, 0], xy_dst[keep, 1])
        u, v = T(xy_src[:, 0], xy_src[:, 1])
        r = np.hypot(u - xy_dst[:, 0], v - xy_dst[:, 1])
        sigma = np.median(r[keep]) / 1.1774      # Rayleigh median -> per-axis sigma
        new = r < max(nsig * sigma, 0.05)
        if new.sum() < T.nparams or (new == keep).all():
            keep = new if new.sum() >= T.nparams else keep
            break
        keep = new
    u, v = T(xy_src[keep, 0], xy_src[keep, 1])
    rms = float(np.sqrt(np.mean((u - xy_dst[keep, 0]) ** 2 + (v - xy_dst[keep, 1]) ** 2)))
    return T, keep, rms


# The 8 symmetries of the square (rotations by 90 deg and reflections).
# Each op maps array coordinates (x, y) of an image of size (W, H) to the
# coordinates of the transformed array.
DIHEDRAL = ["id", "flipx", "flipy", "rot180", "transpose", "rot90", "rot270", "antitranspose"]


def _apply_op(a, op):
    return {"id": a, "flipx": a[:, ::-1], "flipy": a[::-1, :], "rot180": a[::-1, ::-1],
            "transpose": a.T, "rot90": np.rot90(a, 1), "rot270": np.rot90(a, -1),
            "antitranspose": np.rot90(a, 2).T}[op]


def _op_inverse_points(op, q, shape):
    """Map points q (N,2) in op(array) coords back to original array coords."""
    H, W = shape
    x, y = q[:, 0], q[:, 1]
    if op == "id":
        return np.c_[x, y]
    if op == "flipx":
        return np.c_[W - 1 - x, y]
    if op == "flipy":
        return np.c_[x, H - 1 - y]
    if op == "rot180":
        return np.c_[W - 1 - x, H - 1 - y]
    if op == "transpose":
        return np.c_[y, x]
    if op == "rot90":            # np.rot90(a,1)[i,j] = a[j, W-1-i]
        return np.c_[W - 1 - y, x]
    if op == "rot270":           # np.rot90(a,-1)[i,j] = a[H-1-j, i]
        return np.c_[y, H - 1 - x]
    if op == "antitranspose":    # rot180(a).T[i,j] = a[H-1-j, W-1-i]
        return np.c_[W - 1 - y, H - 1 - x]
    raise ValueError(op)


def coarse_alignment(img_ref, img_sci, binning=4, ops=DIHEDRAL):
    """Search orientation (dihedral group) x translation by phase correlation.

    Returns (op, dx, dy, peak, all_peaks): ref pixel p corresponds to
    sci pixel op^{-1}(p + d)."""
    best = None
    peaks = {}
    for op in ops:
        dx, dy, pk = phase_correlation(img_ref, _apply_op(img_sci, op), binning)
        peaks[op] = pk
        if best is None or pk > best[3]:
            best = (op, dx, dy, pk)
    return (*best, peaks)


def register_catalogs(cat_ref, cat_sci, img_ref, img_sci, order=1, radius=2.0,
                      snr_min=10.0, coarse_radius=20.0):
    """Star-based registration; returns transform ref-pixel -> sci-pixel.

    1. orientation + translation from phase correlation;
    2. match bright stars within ``coarse_radius`` and fit an affine
       transform with clipping (absorbs scale / small rotation);
    3. rematch all stars within ``radius`` and refit at the final order.
    """
    op, dx, dy, pk, peaks = coarse_alignment(img_ref, img_sci)
    a = cat_ref[(cat_ref.snr > snr_min) & ~cat_ref.flag_sat]
    b = cat_sci[(cat_sci.snr > snr_min) & ~cat_sci.flag_sat]
    xa = np.c_[a.xwin, a.ywin]
    xb = np.c_[b.xwin, b.ywin]
    guess = _op_inverse_points(op, xa + [dx, dy], img_sci.shape)
    bright_a = np.flatnonzero(a.snr.values > 3 * snr_min)
    bright_b = np.flatnonzero(b.snr.values > 3 * snr_min)
    ia, ib = match_points(guess[bright_a], xb[bright_b], radius=coarse_radius)
    T, keep, rms = fit_transform(xa[bright_a[ia]], xb[bright_b[ib]], order=1)
    for o in sorted({1, order}):
        u, v = T(xa[:, 0], xa[:, 1])
        ia, ib = match_points(np.c_[u, v], xb, radius=radius)
        T, keep, rms = fit_transform(xa[ia], xb[ib], order=o,
                                     center=np.array(img_ref.shape[::-1]) / 2,
                                     scale=max(img_ref.shape) / 2)
    info = dict(orientation=op, coarse_dx=float(dx), coarse_dy=float(dy),
                pc_peak=float(pk), pc_peaks=peaks, n_match=int(keep.sum()), rms=rms,
                ia=a.index.values[ia][keep], ib=b.index.values[ib][keep])
    return T, info


# -------------------------------------------------------------- resampling
def _kernel_1d(t, kind):
    """Interpolation weights for fractional offsets t (taps x offsets)."""
    if kind == "bilinear":
        return np.clip(1 - np.abs(t), 0, None)
    if kind == "bicubic":        # Keys (1981) cubic convolution, a = -0.5
        a = -0.5
        at = np.abs(t)
        return np.where(at <= 1, (a + 2) * at ** 3 - (a + 3) * at ** 2 + 1,
                        np.where(at < 2, a * at ** 3 - 5 * a * at ** 2 + 8 * a * at - 4 * a, 0))
    if kind == "lanczos3":
        return np.where(np.abs(t) < 3, np.sinc(t) * np.sinc(t / 3), 0)
    raise ValueError(kind)


_SUPPORT = {"nearest": 0, "bilinear": 1, "bicubic": 2, "lanczos3": 3}


def resample(image, transform, out_shape, kind="lanczos3", mask=None, var=None,
             chunk=256, conserve_flux=True):
    """Inverse-map ``image`` onto a grid of ``out_shape``.

    ``transform`` maps *output* pixel coords to *input* pixel coords.
    Returns (resampled, out_mask, out_var).  A pixel is masked if any
    input pixel with non-negligible weight is masked or out of bounds.
    Variance is propagated with squared weights.
    """
    ny_in, nx_in = image.shape
    ny, nx = out_shape
    out = np.zeros(out_shape, np.float32)
    omask = np.ones(out_shape, bool)
    ovar = np.zeros(out_shape, np.float32) if var is not None else None
    img = np.nan_to_num(image).astype(np.float32)
    bad = (~np.isfinite(image)) if mask is None else (mask | ~np.isfinite(image))
    badf = bad.astype(np.float32)
    s = _SUPPORT[kind]
    xs = np.arange(nx, dtype=float)
    for y0 in range(0, ny, chunk):
        yy, xx = np.mgrid[y0:min(ny, y0 + chunk), 0:nx].astype(float)
        u, v = transform(xx.ravel(), yy.ravel())
        u = u.reshape(yy.shape)
        v = v.reshape(yy.shape)
        inb = (u >= s) & (u <= nx_in - 1 - s) & (v >= s) & (v <= ny_in - 1 - s)
        if kind == "nearest":
            iu = np.clip(np.round(u).astype(int), 0, nx_in - 1)
            iv = np.clip(np.round(v).astype(int), 0, ny_in - 1)
            val = img[iv, iu]
            mb = bad[iv, iu]
            vv = var[iv, iu] if var is not None else None
        else:
            fu, fv = np.floor(u), np.floor(v)
            offs = np.arange(-s + 1, s + 1)                 # taps
            wu = _kernel_1d((u - fu)[..., None] - offs, kind)
            wv = _kernel_1d((v - fv)[..., None] - offs, kind)
            wu /= wu.sum(-1, keepdims=True)
            wv /= wv.sum(-1, keepdims=True)
            iu0 = fu.astype(int)
            iv0 = fv.astype(int)
            val = np.zeros(u.shape, np.float32)
            mbf = np.zeros(u.shape, np.float32)
            vv = np.zeros(u.shape, np.float32) if var is not None else None
            for a, oy in enumerate(offs):
                iv = np.clip(iv0 + oy, 0, ny_in - 1)
                for b, ox in enumerate(offs):
                    iu = np.clip(iu0 + ox, 0, nx_in - 1)
                    w = wv[..., a] * wu[..., b]
                    val += w * img[iv, iu]
                    mbf += np.abs(w) * badf[iv, iu]
                    if var is not None:
                        vv += w * w * var[iv, iu]
            mb = mbf > 0.02
        sl = slice(y0, y0 + yy.shape[0])
        if conserve_flux:
            jac = np.abs(transform.jacobian_det(xx, yy)).astype(np.float32)
            val = val * jac
            if vv is not None:
                vv = vv * jac * jac
        out[sl] = np.where(inb, val, 0)
        omask[sl] = ~inb | mb
        if ovar is not None:
            ovar[sl] = np.where(inb, vv, 0)
    return out, omask, ovar
