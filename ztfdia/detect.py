"""Stage 3: per-epoch source detection.

Segmentation by thresholding at k * local noise, connected-component
labelling (run-length encoding + union-find, 8-connectivity), marker-based
watershed deblending on the intensity surface, and sub-pixel localisation
by intensity-weighted and Gaussian-windowed centroids.
"""
from __future__ import annotations

import heapq

import numpy as np
import pandas as pd
from scipy import ndimage as ndi


# ------------------------------------------------- connected components
def label_components(binary: np.ndarray):
    """8-connected component labelling.

    Every row is run-length encoded; runs in consecutive rows that touch
    (including diagonally) are merged with a union-find forest.  Returns
    (labels, n) with labels in 1..n and 0 for background, numbered in
    raster order of each component's first run.
    """
    b = np.ascontiguousarray(binary, dtype=bool)
    ny, nx = b.shape
    p = np.zeros((ny, nx + 2), np.int8)
    p[:, 1:-1] = b
    d = np.diff(p, axis=1)
    sy, sx = np.nonzero(d == 1)           # run starts (inclusive)
    _, ex = np.nonzero(d == -1)            # run ends (exclusive)
    nruns = sy.size
    labels = np.zeros((ny, nx), np.int32)
    if nruns == 0:
        return labels, 0
    parent = list(range(nruns))

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:          # path compression
            parent[i], i = root, parent[i]
        return root

    row_start = np.searchsorted(sy, np.arange(ny + 1))
    sxl, exl = sx.tolist(), ex.tolist()
    for r in range(ny - 1):
        a0, a1 = row_start[r], row_start[r + 1]
        b0, b1 = a1, row_start[r + 2]
        i, j = a0, b0
        while i < a1 and j < b1:
            # runs [s, e) in adjacent rows are 8-connected iff s_i <= e_j and s_j <= e_i
            if sxl[i] <= exl[j] and sxl[j] <= exl[i]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
            if exl[i] < exl[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(i) for i in range(nruns)])
    uniq, comp = np.unique(roots, return_inverse=True)
    n = uniq.size
    lengths = ex - sx
    start_flat = sy * nx + sx
    offs = np.cumsum(lengths) - lengths
    flat = np.repeat(start_flat - offs, lengths) + np.arange(lengths.sum())
    labels.ravel()[flat] = np.repeat(comp + 1, lengths)
    return labels, n


# ------------------------------------------------------------ deblending
def _local_peaks(img, comp_mask, min_height, min_sep=3):
    mx = ndi.maximum_filter(img, size=2 * min_sep + 1, mode="nearest")
    pk = (img == mx) & comp_mask & (img > min_height)
    return np.argwhere(pk)


def watershed(img: np.ndarray, region: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """Priority-flood watershed of -img restricted to ``region``.

    ``markers`` is an (m, 2) array of (y, x) seeds; returns labels 1..m.
    Pixels are flooded from the brightest downwards, each joining the
    basin of the already-labelled neighbour that reached it first.
    """
    lab = np.zeros(img.shape, np.int32)
    heap = []
    for k, (y, x) in enumerate(markers, start=1):
        lab[y, x] = k
        heapq.heappush(heap, (-float(img[y, x]), int(y), int(x), k))
    ny, nx = img.shape
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while heap:
        _, y, x, k = heapq.heappop(heap)
        for dy, dx in nb:
            yy, xx = y + dy, x + dx
            if 0 <= yy < ny and 0 <= xx < nx and region[yy, xx] and lab[yy, xx] == 0:
                lab[yy, xx] = k
                heapq.heappush(heap, (-float(img[yy, xx]), yy, xx, k))
    return lab


def deblend(labels, n, smooth, rms, thresh, min_area=25, peak_nsig=8.0,
            min_sep=3, max_peaks=200):
    """Split blended components with >= 2 significant peaks by watershed."""
    objs = ndi.find_objects(labels)
    out = labels.copy()
    nxt = n + 1
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        comp = labels[sl] == i
        if comp.sum() < min_area:
            continue
        sub = smooth[sl]
        level = thresh * np.median(rms[sl][comp])
        pk = _local_peaks(sub, comp, level + peak_nsig * np.median(rms[sl][comp]),
                          min_sep=min_sep)
        if len(pk) < 2:
            continue
        if len(pk) > max_peaks:   # keep the brightest peaks only
            v = sub[pk[:, 0], pk[:, 1]]
            pk = pk[np.argsort(v)[::-1][:max_peaks]]
        ws = watershed(sub, comp, pk)
        tgt = out[sl]
        for k in range(2, len(pk) + 1):
            tgt[ws == k] = nxt
            nxt += 1
    # relabel compactly
    uniq, inv = np.unique(out, return_inverse=True)
    return inv.reshape(out.shape).astype(np.int32), uniq.size - 1


# ------------------------------------------------------- measurements
def measure(image, labels, n, mask=None, saturated=None):
    """Isophotal photometry and second moments of each labelled segment."""
    lab = labels.ravel()
    sel = lab > 0
    l = lab[sel]
    v = np.clip(image.ravel()[sel], 0, None).astype(np.float64)
    ny, nx = image.shape
    yy, xx = np.divmod(np.flatnonzero(sel), nx)
    nb = n + 1
    area = np.bincount(l, minlength=nb)
    f = np.bincount(l, weights=v, minlength=nb)
    fs = np.where(f > 0, f, 1.0)
    x = np.bincount(l, weights=v * xx, minlength=nb) / fs
    y = np.bincount(l, weights=v * yy, minlength=nb) / fs
    x2 = np.bincount(l, weights=v * xx * xx, minlength=nb) / fs - x * x
    y2 = np.bincount(l, weights=v * yy * yy, minlength=nb) / fs - y * y
    xy = np.bincount(l, weights=v * xx * yy, minlength=nb) / fs - x * y
    peak = np.zeros(nb)
    np.maximum.at(peak, l, image.ravel()[sel])
    # principal axes of the second-moment tensor
    t1 = (x2 + y2) / 2
    t2 = np.sqrt(np.clip(((x2 - y2) / 2) ** 2 + xy ** 2, 0, None))
    a = np.sqrt(np.clip(t1 + t2, 1e-6, None))
    b = np.sqrt(np.clip(t1 - t2, 1e-6, None))
    theta = 0.5 * np.arctan2(2 * xy, x2 - y2)
    cat = pd.DataFrame(dict(id=np.arange(nb), x=x, y=y, flux=f, area=area,
                            peak=peak, a=a, b=b, theta=theta,
                            fwhm=2.3548 * np.sqrt((a ** 2 + b ** 2) / 2)))
    cat["flag_mask"] = False
    cat["flag_sat"] = False
    if mask is not None:
        cat["flag_mask"] = np.bincount(l, weights=mask.ravel()[sel], minlength=nb) > 0
    if saturated is not None:
        cat["flag_sat"] = np.bincount(l, weights=saturated.ravel()[sel], minlength=nb) > 0
    return cat.iloc[1:].reset_index(drop=True)


def windowed_centroid(image, x0, y0, sigma, niter=10, half=None, tol=1e-3):
    """Gaussian-windowed iterative centroid (SExtractor XWIN/YWIN style).

    x_{k+1} = x_k + 2 * sum(w I dx) / sum(w I), with w a Gaussian of width
    ``sigma`` centred on the current estimate.  Vectorised over sources.
    """
    x = np.asarray(x0, float).copy()
    y = np.asarray(y0, float).copy()
    if x.size == 0:
        return x, y
    sigma = np.broadcast_to(np.asarray(sigma, float), x.shape)
    half = int(np.ceil(4 * np.max(sigma))) if half is None else half
    ny, nx = image.shape
    off = np.arange(-half, half + 1)
    for _ in range(niter):
        ix, iy = np.round(x).astype(int), np.round(y).astype(int)
        gx = np.clip(ix[:, None] + off[None, :], 0, nx - 1)
        gy = np.clip(iy[:, None] + off[None, :], 0, ny - 1)
        st = image[gy[:, :, None], gx[:, None, :]]
        dx = (ix[:, None] + off[None, :] - x[:, None])[:, None, :]
        dy = (iy[:, None] + off[None, :] - y[:, None])[:, :, None]
        r2 = dx ** 2 + dy ** 2
        w = np.exp(-r2 / (2 * sigma[:, None, None] ** 2)) * (r2 <= (4 * sigma[:, None, None]) ** 2)
        wi = w * st
        s = wi.sum(axis=(1, 2))
        ok = s > 0
        ddx = np.where(ok, 2 * (wi * dx).sum(axis=(1, 2)) / np.where(ok, s, 1), 0)
        ddy = np.where(ok, 2 * (wi * dy).sum(axis=(1, 2)) / np.where(ok, s, 1), 0)
        ddx, ddy = np.clip(ddx, -1, 1), np.clip(ddy, -1, 1)
        x += ddx
        y += ddy
        if np.max(np.abs(ddx) + np.abs(ddy)) < tol:
            break
    return x, y


def detect_sources(image, rms, mask=None, saturated=None, thresh=3.0,
                   min_area=5, fwhm=2.0, do_deblend=True, deblend_nsig=8.0):
    """Full per-epoch detection: smooth -> threshold -> label -> deblend -> measure.

    ``image`` must be background-subtracted.  The detection image is
    filtered with a Gaussian matched to the PSF (as SExtractor does), and
    the threshold is expressed in units of the filtered noise.
    """
    sig = fwhm / 2.3548
    img = np.where(mask, 0.0, image) if mask is not None else image
    smooth = ndi.gaussian_filter(img.astype(np.float32), sig)
    # noise of the smoothed image (white-noise approximation)
    k = np.exp(-(np.arange(-15, 16) ** 2) / (2 * sig ** 2))
    k2d = np.outer(k, k)
    k2d /= k2d.sum()
    srms = rms * np.sqrt((k2d ** 2).sum())
    binary = smooth > thresh * srms
    if mask is not None:
        binary &= ~mask
    labels, n = label_components(binary)
    if n == 0:
        return pd.DataFrame(), labels
    area = np.bincount(labels.ravel(), minlength=n + 1)
    small = area < min_area
    small[0] = False
    labels[small[labels]] = 0
    labels, n = label_components(labels > 0)
    if do_deblend:
        labels, n = deblend(labels, n, smooth, srms, thresh, peak_nsig=deblend_nsig)
    cat = measure(img, labels, n, mask=mask, saturated=saturated)
    cat = cat[cat.area >= min_area].reset_index(drop=True)
    xw, yw = windowed_centroid(img, cat.x.values, cat.y.values, sig)
    cat["xwin"], cat["ywin"] = xw, yw
    # aperture flux and S/N in a fixed aperture (r = 1.5 FWHM)
    cat["snr"] = cat.flux / np.maximum(rms[np.clip(cat.y.round().astype(int), 0, image.shape[0] - 1),
                                           np.clip(cat.x.round().astype(int), 0, image.shape[1] - 1)]
                                       * np.sqrt(cat.area), 1e-6)
    return cat, labels
