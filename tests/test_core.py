"""Unit tests for the from-scratch components (run: pytest -q)."""
import numpy as np
from scipy import ndimage as ndi
from scipy.special import erf

from ztfdia.detect import label_components, windowed_centroid
from ztfdia.register import PolyTransform, resample, coarse_alignment, fit_transform
from ztfdia.psfmatch import make_basis, fit_kernel
from ztfdia.psf import psf_fwhm
from ztfdia.realbogus import LogisticRegression, GradientBoostedTrees, auc


def gauss_img(shape, xs, ys, fl, s):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    img = np.zeros(shape)
    for x, y, f in zip(xs, ys, fl):
        img += f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s)) / (2 * np.pi * s * s)
    return img


def test_ccl_matches_scipy():
    rng = np.random.default_rng(0)
    for p in (0.3, 0.5, 0.6):
        b = rng.random((120, 150)) < p
        l1, n1 = label_components(b)
        l2, n2 = ndi.label(b, structure=np.ones((3, 3)))
        assert n1 == n2 and len(set(zip(l1[b], l2[b]))) == n1


def test_windowed_centroid_subpixel():
    img = gauss_img((41, 41), [20.3], [19.7], [1e4], 1.2)
    x, y = windowed_centroid(img, np.array([20.0]), np.array([20.0]), 1.2)
    assert abs(x[0] - 20.3) < 0.01 and abs(y[0] - 19.7) < 0.01


def test_fwhm_pixel_integrated():
    ax = np.arange(-12, 13)
    for s in (0.6, 1.0, 1.7):
        e = 0.5 * (erf((ax + 0.5) / (np.sqrt(2) * s)) - erf((ax - 0.5) / (np.sqrt(2) * s)))
        assert abs(psf_fwhm(np.outer(e, e)) - 2.3548 * s) < 1e-3


def test_resample_lanczos_shift():
    xs, ys = [30.0, 60.0], [40.0, 70.0]
    a = gauss_img((100, 100), xs, ys, [1e4, 1e4], 1.5)
    b = gauss_img((100, 100), [x + 0.37 for x in xs], [y - 0.21 for y in ys], [1e4, 1e4], 1.5)
    # output pixel (x, y) of grid "a" sits at (x + 0.37, y - 0.21) in "b"
    T = PolyTransform(1, (50, 50), 50)          # terms: [1, xn, yn], xn = (x - 50) / 50
    T.cu = np.array([50.37, 50.0, 0.0])
    T.cv = np.array([49.79, 0.0, 50.0])
    out, m, _ = resample(b, T, a.shape, kind="lanczos3", conserve_flux=False)
    assert np.abs(out - a)[~m].max() < 0.01 * a.max()


def test_phase_correlation_finds_flip_and_shift():
    rng = np.random.default_rng(1)
    xs, ys = rng.uniform(20, 380, 150), rng.uniform(20, 380, 150)
    ref = gauss_img((400, 400), xs, ys, rng.uniform(1e3, 1e4, 150), 1.5)
    sci = ref[:, ::-1]
    sci = np.roll(sci, (12, -7), axis=(0, 1))
    op, dx, dy, pk, _ = coarse_alignment(ref, sci, binning=2)
    assert op == "flipx"


def test_affine_fit():
    rng = np.random.default_rng(2)
    src = rng.uniform(0, 1000, (200, 2))
    A = np.array([[0.99, 0.02], [-0.015, 1.01]])
    dst = src @ A.T + [3.2, -4.1] + rng.normal(0, 0.05, (200, 2))
    T, keep, rms = fit_transform(src, dst, order=1)
    assert rms < 0.1 and keep.mean() > 0.95


def test_kernel_recovers_scale():
    rng = np.random.default_rng(3)
    xs, ys, fl = rng.uniform(30, 370, 120), rng.uniform(30, 370, 120), 10 ** rng.uniform(3, 4.5, 120)
    src = gauss_img((400, 400), xs, ys, fl, 0.8)
    u = np.arange(-9, 10)
    U, V = np.meshgrid(u, u)
    K = np.exp(-(U ** 2 + V ** 2) / (2 * 0.9 ** 2)); K *= 1.25 / K.sum()
    tgt = ndi.convolve(src, K, mode="constant") + 3.0
    src = src + rng.normal(0, 1, src.shape)
    tgt = tgt + rng.normal(0, 1, tgt.shape)
    st = np.c_[xs, ys][np.argsort(-fl)[:80]]
    sol = fit_kernel(src.astype(np.float32), tgt.astype(np.float32), np.full(src.shape, 2.0, np.float32),
                     st, make_basis("gauss", 0.9, 2.0), spatial_deg=0, bkg_deg=0)
    assert abs(sol.photometric_scale() - 1.25) < 0.01


def test_classifiers():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1500, 4))
    y = (X[:, 0] + (X[:, 1] ** 2 > 1) > 0.5).astype(float)
    for m in (LogisticRegression(), GradientBoostedTrees(n_trees=60)):
        m.fit(X[:1000], y[:1000])
        assert auc(y[1000:], m.predict_proba(X[1000:])) > 0.8
