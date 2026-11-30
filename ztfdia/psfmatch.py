"""Stage 5: PSF matching (Alard & Lupton 1998; Alard 2000; Bramich 2008).

We seek a convolution kernel K and a smooth background b minimising

    sum_x [ (I_src * K)(x) + b(x) - I_tgt(x) ]^2 / sigma^2(x)

over stamps centred on bright isolated stars.  Expanding K in a fixed
basis {B_k} with spatially varying coefficients a_k(x, y) = sum_j a_kj P_j(x, y)
makes the problem *linear* in a_kj, so it is solved by (weighted)
normal equations.

Bases implemented
-----------------
* ``gauss`` (Alard-Lupton): Gaussians of several widths modulated by
  polynomials u^i v^j, i + j <= d_g.  Every function is separable, so a
  convolution costs two 1-D passes.
* ``delta`` (Bramich): one free coefficient per kernel pixel.

Normalisation: B_0 sums to one and every other basis function is made
zero-sum (B_k <- B_k - sum(B_k) B_0), so the photometric scale of the
match is carried by a_0 alone (Alard 2000).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi


# =============================================================== bases
@dataclass
class GaussBasis:
    sigmas: tuple = (0.5, 1.0, 2.0)
    degrees: tuple = (6, 4, 2)
    half: int = 9
    terms: list = field(default_factory=list, init=False)   # (fx, fy) 1-D factors
    sums: np.ndarray = field(default=None, init=False)

    def __post_init__(self):
        u = np.arange(-self.half, self.half + 1, dtype=np.float64)
        self.terms = []
        for s, d in zip(self.sigmas, self.degrees):
            g = np.exp(-u ** 2 / (2 * s * s))
            for tot in range(d + 1):
                for i in range(tot, -1, -1):
                    j = tot - i
                    self.terms.append((g * (u / s) ** i, g * (u / s) ** j))
        sums = np.array([fx.sum() * fy.sum() for fx, fy in self.terms])
        scale = np.array([np.abs(fx).sum() * np.abs(fy).sum() for fx, fy in self.terms])
        # first function normalised to unit sum
        fx, fy = self.terms[0]
        n = np.sqrt(sums[0])
        self.terms[0] = (fx / n, fy / n)
        sums[0] = 1.0
        # only functions with even powers in both axes have a non-zero sum;
        # they are made zero-sum by subtracting sum(B_k) * B_0
        sums[np.abs(sums) < 1e-10 * scale] = 0.0
        self.sums = sums

    @property
    def n(self):
        return len(self.terms)

    def conv_raw(self, img, k):
        fx, fy = self.terms[k]
        out = ndi.convolve1d(img, fx.astype(np.float32), axis=1, mode="constant")
        return ndi.convolve1d(out, fy.astype(np.float32), axis=0, mode="constant")

    def iter_conv(self, img):
        """Yield (k, img * B'_k) for the normalised basis B'_k."""
        c0 = self.conv_raw(img, 0)
        yield 0, c0
        for k in range(1, self.n):
            ck = self.conv_raw(img, k)
            if self.sums[k] != 0.0:
                ck -= np.float32(self.sums[k]) * c0
            yield k, ck

    def kernel_image(self, coeffs):
        K = np.zeros((2 * self.half + 1,) * 2)
        B0 = np.outer(self.terms[0][1], self.terms[0][0])
        for k, a in enumerate(coeffs):
            fx, fy = self.terms[k]
            Bk = np.outer(fy, fx)
            if k > 0 and self.sums[k] != 0:
                Bk = Bk - self.sums[k] * B0
            K += a * Bk
        return K


@dataclass
class DeltaBasis:
    """Bramich (2008) pixel basis restricted to a disk of radius ``half``."""
    half: int = 7
    offsets: list = field(default_factory=list, init=False)

    def __post_init__(self):
        r = self.half
        offs = [(0, 0)] + [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
                           if (dy or dx) and dy * dy + dx * dx <= r * r]
        self.offsets = offs

    @property
    def n(self):
        return len(self.offsets)

    @staticmethod
    def _shift(img, dy, dx):
        out = np.zeros_like(img)
        ny, nx = img.shape
        ys = slice(max(dy, 0), ny + min(dy, 0))
        yd = slice(max(-dy, 0), ny + min(-dy, 0))
        xs = slice(max(dx, 0), nx + min(dx, 0))
        xd = slice(max(-dx, 0), nx + min(-dx, 0))
        out[ys, xs] = img[yd, xd]      # (img * delta_{dy,dx})(y, x) = img(y-dy, x-dx)
        return out

    def iter_conv(self, img):
        yield 0, img.copy()
        for k, (dy, dx) in enumerate(self.offsets[1:], start=1):
            yield k, self._shift(img, dy, dx) - img

    def kernel_image(self, coeffs):
        r = self.half
        K = np.zeros((2 * r + 1, 2 * r + 1))
        K[r, r] = coeffs[0]
        for a, (dy, dx) in zip(coeffs[1:], self.offsets[1:]):
            K[r + dy, r + dx] += a
            K[r, r] -= a
        return K


def make_basis(kind, sigma_k, fwhm_tgt, degrees=(6, 4, 2), half=None):
    """Basis scaled to the expected matching-kernel width sigma_k (pixels)."""
    if half is None:
        half = int(max(7, np.ceil(3.5 * fwhm_tgt)))
    if kind == "gauss":
        s = max(sigma_k, 0.5)
        sig = tuple(max(0.35, f * s) for f in (0.5, 1.0, 2.0))[:len(degrees)]
        return GaussBasis(sigmas=sig, degrees=tuple(degrees), half=half)
    if kind == "gauss1":            # single Gaussian, no polynomials
        return GaussBasis(sigmas=(max(sigma_k, 0.35),), degrees=(0,), half=half)
    if kind == "delta":
        return DeltaBasis(half=min(half, 7))
    raise ValueError(kind)


# ====================================================== spatial polynomials
def poly_terms(xn, yn, deg):
    return [xn ** i * yn ** (k - i) for k in range(deg + 1) for i in range(k, -1, -1)]


def n_poly(deg):
    return (deg + 1) * (deg + 2) // 2


# ============================================================= solution
@dataclass
class KernelSolution:
    basis: object
    coeffs: np.ndarray          # (n_basis, n_spatial)
    bkg_coeffs: np.ndarray      # (n_bkg,)
    spatial_deg: int
    bkg_deg: int
    shape: tuple
    stamps_used: np.ndarray
    stamp_chi2: np.ndarray
    norm_constant: bool

    def _norm(self, x, y):
        ny, nx = self.shape
        return (np.asarray(x) - nx / 2) / (nx / 2), (np.asarray(y) - ny / 2) / (ny / 2)

    def coeffs_at(self, x, y):
        xn, yn = self._norm(x, y)
        P = np.array(poly_terms(xn, yn, self.spatial_deg))
        return self.coeffs @ P

    def kernel_at(self, x, y):
        return self.basis.kernel_image(self.coeffs_at(x, y))

    def photometric_scale(self, x=None, y=None):
        if x is None:
            x, y = self.shape[1] / 2, self.shape[0] / 2
        return float(self.kernel_at(x, y).sum())

    def background(self):
        ny, nx = self.shape
        yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
        xn, yn = self._norm(xx, yy)
        b = np.zeros(self.shape, np.float32)
        for c, t in zip(self.bkg_coeffs, poly_terms(xn, yn, self.bkg_deg)):
            b += np.float32(c) * t
        return b

    def apply(self, img):
        """Convolve a full image with the spatially varying kernel (+ background)."""
        ny, nx = self.shape
        xn = ((np.arange(nx, dtype=np.float32) - nx / 2) / (nx / 2))[None, :]
        yn = ((np.arange(ny, dtype=np.float32) - ny / 2) / (ny / 2))[:, None]
        P = poly_terms(xn, yn, self.spatial_deg)
        out = np.zeros(self.shape, np.float32)
        for k, ck in self.basis.iter_conv(img.astype(np.float32)):
            w = np.zeros(self.shape, np.float32) if self.spatial_deg else None
            if self.spatial_deg:
                for c, t in zip(self.coeffs[k], P):
                    if c != 0:
                        w += np.float32(c) * t
                out += w * ck
            else:
                out += np.float32(self.coeffs[k, 0]) * ck
        return out + self.background()


# ================================================================ fitting
def _stamp_region(img, x, y, half):
    ix, iy = int(round(x)), int(round(y))
    return img[iy - half:iy + half + 1, ix - half:ix + half + 1], ix, iy


def fit_kernel(src, tgt, var, stamps_xy, basis, mask=None, stamp_half=None,
               spatial_deg=2, bkg_deg=1, norm_constant=True, nclip=3, clip_sigma=3.0,
               ridge=1e-9, fixed_norm=None):
    """Solve for the kernel by weighted linear least squares over stamps.

    src, tgt : registered, background-subtracted images on the same grid
    var      : per-pixel variance used for weights (tgt + src)
    stamps_xy: (N, 2) stamp centres (x, y)
    fixed_norm: if given, the kernel sum a_0 is fixed to this value (e.g. the
               large-aperture flux ratio of matched stars) and only the
               zero-sum shape terms and the background are fitted.  Because
               every other basis function sums to zero, this pins the total
               photometric scale without restricting the kernel's shape.
    """
    ny, nx = tgt.shape
    hk = basis.half
    hs = stamp_half or max(hk + 4, 10)
    nb, nsp, nbk = basis.n, n_poly(spatial_deg), n_poly(bkg_deg)
    # parameter layout: [a_0 (constant or spatial), a_k * P_j ..., background]
    n0 = 0 if fixed_norm is not None else (1 if norm_constant else nsp)
    npar = n0 + (nb - 1) * nsp + nbk
    blocks = []                      # per stamp: (AtWA, AtWy, ytWy, npix, x, y)
    for (x, y) in stamps_xy:
        ix, iy = int(round(x)), int(round(y))
        if ix - hs - hk < 0 or iy - hs - hk < 0 or ix + hs + hk >= nx or iy + hs + hk >= ny:
            continue
        sreg = src[iy - hs - hk:iy + hs + hk + 1, ix - hs - hk:ix + hs + hk + 1].astype(np.float32)
        t = tgt[iy - hs:iy + hs + 1, ix - hs:ix + hs + 1].astype(np.float64)
        v = var[iy - hs:iy + hs + 1, ix - hs:ix + hs + 1].astype(np.float64)
        if mask is not None and mask[iy - hs - hk:iy + hs + hk + 1, ix - hs - hk:ix + hs + hk + 1].any():
            continue
        if not (np.isfinite(sreg).all() and np.isfinite(t).all()):
            continue
        xn, yn = (x - nx / 2) / (nx / 2), (y - ny / 2) / (ny / 2)
        Pj = np.array(poly_terms(np.float64(xn), np.float64(yn), spatial_deg))
        A = np.empty((t.size, npar))
        col = 0
        t = t.ravel()
        for k, ck in basis.iter_conv(sreg):
            c = ck[hk:-hk, hk:-hk].ravel().astype(np.float64)
            if k == 0 and fixed_norm is not None:
                t = t - fixed_norm * c          # move the fixed term to the data side
                col = 0
            elif k == 0 and norm_constant:
                A[:, 0] = c
                col = 1
            else:
                A[:, col:col + nsp] = c[:, None] * Pj[None, :]
                col += nsp
        yy, xx = np.mgrid[iy - hs:iy + hs + 1, ix - hs:ix + hs + 1]
        bx, by = (xx.ravel() - nx / 2) / (nx / 2), (yy.ravel() - ny / 2) / (ny / 2)
        for t_ in poly_terms(bx, by, bkg_deg):
            A[:, col] = t_
            col += 1
        w = 1.0 / np.clip(v.ravel(), 1e-6, None)
        Aw = A * w[:, None]
        blocks.append((A.T @ Aw, Aw.T @ t, float((t ** 2 * w).sum()),
                       t.size, x, y))
    if len(blocks) < max(10, npar // 50):
        raise RuntimeError(f"too few usable stamps ({len(blocks)})")
    use = np.ones(len(blocks), bool)
    for it in range(nclip + 1):
        M = sum(b[0] for b, u in zip(blocks, use) if u)
        r = sum(b[1] for b, u in zip(blocks, use) if u)
        M = M + ridge * np.trace(M) / npar * np.eye(npar)
        a = np.linalg.solve(M, r)
        chi2 = np.array([(b[2] - 2 * a @ b[1] + a @ b[0] @ a) / b[3] for b in blocks])
        med = np.median(chi2[use])
        mad = 1.4826 * np.median(np.abs(chi2[use] - med))
        new = chi2 < med + clip_sigma * max(mad, 1e-3)
        if it == nclip or (new == use).all():
            break
        use = new
    coeffs = np.zeros((nb, nsp))
    if fixed_norm is not None:
        coeffs[0, 0] = fixed_norm
        coeffs[1:] = a[:(nb - 1) * nsp].reshape(nb - 1, nsp)
    elif norm_constant:
        coeffs[0, 0] = a[0]
        coeffs[1:] = a[1:1 + (nb - 1) * nsp].reshape(nb - 1, nsp)
    else:
        coeffs[:] = a[:nb * nsp].reshape(nb, nsp)
    return KernelSolution(basis=basis, coeffs=coeffs, bkg_coeffs=a[-nbk:],
                          spatial_deg=spatial_deg, bkg_deg=bkg_deg, shape=tgt.shape,
                          stamps_used=np.array([[b[4], b[5]] for b, u in zip(blocks, use) if u]),
                          stamp_chi2=chi2, norm_constant=norm_constant or fixed_norm is not None)
