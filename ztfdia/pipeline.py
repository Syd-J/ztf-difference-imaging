"""End-to-end difference imaging for one (science, reference) pair."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from .background import estimate_background, robust_std
from .detect import detect_sources
from .io import Frame, load_frame, load_ztf_mask
from .preprocess import dilate, lacosmic, saturation_mask, variance_from_ccd
from .psf import build_epsf, psf_fwhm, select_psf_stars
from .psfmatch import fit_kernel, make_basis
from .register import register_catalogs, resample
from .subtract import find_peaks, matched_filter_snr, measure_candidates


@dataclass
class Config:
    bkg_box: int = 64             # mesh for per-epoch detection catalogs
    sub_bkg: str = "global"       # sky removed before PSF matching: global | mesh
    cr_reject: bool = True
    cr_objlim: float = 8.0
    det_thresh: float = 3.0
    reg_order: int = 2            # 1 = affine (proposal baseline), 2-3 absorb distortion
    interp: str = "lanczos3"      # nearest | bilinear | bicubic | lanczos3
    method: str = "al"            # al | zogy | naive
    basis: str = "gauss"          # gauss | gauss1 | delta
    degrees: tuple = (6, 4, 2)
    spatial_deg: int = 2
    bkg_deg: int = 2
    direction: str = "auto"       # auto | sci (convolve science) | ref (convolve reference)
    n_stamps: int = 300
    snr_thresh: float = 5.0
    psf_half: int = 12
    sat_frac: float = 0.9         # mask pixels above sat_frac * SATURATE (non-linearity)
    kernel_half_fwhm: float = 3.5 # kernel half-width in units of the target FWHM
    norm: str = "aperture"        # kernel sum: "aperture" (fixed to large-aperture star
                                  # flux ratio) | "fit" (free, set by stamp cores)
    norm_radius: float = 20.0     # aperture radius (px) for the flux-ratio measurement

    def as_dict(self):
        return asdict(self)


def _sub_background(data, bad, bkg_mesh, cfg):
    """Sky removed before PSF matching.

    A fine mesh would partly absorb extended galaxies (differently in each
    epoch, since seeing and depth differ), leaving large-scale residuals.
    By default only a global clipped sky level is removed and the smooth
    remainder is absorbed by the background polynomial of the kernel fit.
    """
    if cfg.sub_bkg == "mesh":
        return bkg_mesh
    from .background import mesh_statistics
    mode, _ = mesh_statistics(data, bad, box=256)
    return np.float32(np.nanmedian(mode))


# ----------------------------------------------------------------- reference
def prepare_reference(ref_path, unc_path, cfg: Config) -> Frame:
    r = load_frame(ref_path)
    unc = fits.getdata(unc_path).astype(np.float32)
    sat = saturation_mask(r.data, r.saturate, frac=cfg.sat_frac)
    bad = sat | ~np.isfinite(unc) | ~np.isfinite(r.data) | (unc <= 0)
    bkg, rms = estimate_background(r.data, bad, box=cfg.bkg_box)
    det = np.where(bad, 0.0, r.data - bkg).astype(np.float32)
    data = np.where(bad, 0.0, r.data - _sub_background(r.data, bad, bkg, cfg)).astype(np.float32)
    var = np.where(bad, 1e6, unc ** 2).astype(np.float32)
    # the coadd uncertainty map ignores pixel covariance from resampling;
    # rescale so that its sky level matches the measured scatter
    k = (np.median(rms[~bad]) ** 2) / np.median(var[~bad & (np.abs(data) < 3 * rms)])
    var *= np.float32(max(k, 1.0))
    fw0 = float(r.header.get("MEDFWHM", 2.0)) / 1.0
    cat, _ = detect_sources(det, rms, bad, sat, thresh=cfg.det_thresh, fwhm=fw0)
    stars = select_psf_stars(cat, data.shape, cfg.psf_half)
    P, nps = build_epsf(det, stars, cfg.psf_half, bad)
    f = Frame(data=data, header=r.header, wcs=r.wcs, mask=bad, var=var, bkg=bkg, bkg_rms=rms)
    f.meta.update(cat=cat, sat=sat, psf=P, fwhm=psf_fwhm(P), n_psf_stars=nps,
                  raw=r.data)
    return f


# ------------------------------------------------------------------- science
def prepare_science(sci_path, msk_path, cfg: Config, inject=None) -> Frame:
    s = load_frame(sci_path)
    if inject is not None:                 # synthetic sources go into the raw pixels
        s.data = inject(s.data, s)
    ztfmask = load_ztf_mask(msk_path) if msk_path else np.zeros(s.shape, bool)
    sat = saturation_mask(s.data, s.saturate, frac=cfg.sat_frac)
    bad = ztfmask | sat | ~np.isfinite(s.data)
    data = s.data
    crmask = np.zeros(s.shape, bool)
    if cfg.cr_reject:
        data, crmask = lacosmic(s.data, s.gain, float(s.header.get("READNOI", 8.0)),
                                objlim=cfg.cr_objlim, niter=1, mask=bad)
        bad |= dilate(crmask, 1)
    bkg, rms = estimate_background(data, bad, box=cfg.bkg_box)
    var = variance_from_ccd(data, s.gain, float(s.header.get("READNOI", 8.0)))
    k = (np.median(rms[~bad]) ** 2) / np.median(var[~bad & (np.abs(data - bkg) < 3 * rms)])
    var *= np.float32(max(k, 1.0))
    det = np.where(bad, 0.0, data - bkg).astype(np.float32)
    bs = np.where(bad, 0.0, data - _sub_background(data, bad, bkg, cfg)).astype(np.float32)
    seeing_px = float(s.header.get("SEEING", 2.0)) / float(s.header.get("PIXSCALE", 1.0))
    cat, _ = detect_sources(det, rms, bad, sat, thresh=cfg.det_thresh, fwhm=seeing_px)
    f = Frame(data=bs, header=s.header, wcs=s.wcs, mask=bad, var=var, bkg=bkg, bkg_rms=rms)
    f.meta.update(cat=cat, sat=sat, crmask=crmask, n_cr=int(crmask.sum()))
    return f


# --------------------------------------------------------------- stamps
def select_stamps(cat_ref, cat_sci, ia, ib, shape, mask, n=300, half=20, grid=5):
    """Bright, unsaturated, isolated stars matched in both epochs, spread over the field."""
    a = cat_ref.loc[ia].reset_index(drop=True)
    b = cat_sci.loc[ib].reset_index(drop=True)
    ok = (~a.flag_sat.values) & (~b.flag_sat.values) & (a.snr.values > 20) & (b.snr.values > 15)
    ny, nx = shape
    ok &= (a.xwin > half) & (a.xwin < nx - half) & (a.ywin > half) & (a.ywin < ny - half)
    tree = cKDTree(np.c_[cat_ref.xwin, cat_ref.ywin])
    fl = cat_ref.flux.values
    iso = np.array([np.sum(fl[nb] > 0.05 * f) == 1 for f, nb in
                    zip(a.flux.values, tree.query_ball_point(np.c_[a.xwin, a.ywin], 12))])
    ok &= iso
    a = a[ok]
    gx = np.minimum((a.xwin / nx * grid).astype(int), grid - 1)
    gy = np.minimum((a.ywin / ny * grid).astype(int), grid - 1)
    a = a.assign(cell=gy * grid + gx).sort_values("snr", ascending=False)
    per = max(1, n // (grid * grid))
    sel = a.groupby("cell").head(per)
    if len(sel) < n:   # top up with the brightest remaining
        sel = pd.concat([sel, a.drop(sel.index).head(n - len(sel))])
    return np.c_[sel.xwin.values, sel.ywin.values]


def aperture_flux_ratio(src, tgt, xy, mask, r=20.0):
    """Median tgt/src flux ratio of stars in large apertures (local annulus sky).

    Stamp-based kernel fits are dominated by PSF cores; if the two PSFs
    have different extended wings, the fitted kernel sum then differs from
    the true total-flux ratio, and extended emission (galaxies) is
    mis-scaled.  Large apertures measure the total ratio directly.
    """
    h = int(np.ceil(r + 8))
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    rr = np.hypot(xx, yy)
    ap, an = rr <= r, (rr > r + 2) & (rr <= r + 7)
    ny, nx = tgt.shape
    rat = []
    for x, y in xy:
        ix, iy = int(round(x)), int(round(y))
        if ix < h or iy < h or ix >= nx - h or iy >= ny - h:
            continue
        sl = (slice(iy - h, iy + h + 1), slice(ix - h, ix + h + 1))
        if mask[sl].any():
            continue
        s_, t_ = src[sl].astype(float), tgt[sl].astype(float)
        fs = (s_ - np.median(s_[an]))[ap].sum()
        ft = (t_ - np.median(t_[an]))[ap].sum()
        if fs > 0 and ft > 0:
            rat.append(ft / fs)
    rat = np.array(rat)
    if rat.size < 10:
        return None, rat.size
    med = np.median(rat)
    rat = rat[np.abs(rat - med) < 3 * 1.4826 * np.median(np.abs(rat - med))]
    return float(np.median(rat)), int(rat.size)


# ------------------------------------------------------------- one epoch
@dataclass
class Result:
    D: np.ndarray
    var: np.ndarray
    mask: np.ndarray
    snr: np.ndarray
    psf: np.ndarray
    zp: float
    cands: pd.DataFrame
    sci_res: np.ndarray
    ref: Frame
    sci: Frame
    transform: object
    kernel: object = None
    info: dict = field(default_factory=dict)


def run_epoch(sci_path, msk_path, ref: Frame, cfg: Config = None, inject=None,
              reuse: Result | None = None, reuse_kernel: bool = True,
              verbose=True) -> Result:
    """Process one science exposure against a prepared reference.

    ``reuse`` lets injection runs skip re-solving registration and the
    kernel (the injected sources are faint and do not move either fit),
    which isolates their effect on detection.
    """
    cfg = cfg or Config()
    t0 = time.time()
    times = {}
    sci = prepare_science(sci_path, msk_path, cfg, inject=inject)
    times["preprocess+bkg+detect"] = time.time() - t0

    # ---- registration
    t = time.time()
    if reuse is None:
        T, rinfo = register_catalogs(ref.meta["cat"], sci.meta["cat"], ref.data, sci.data,
                                     order=cfg.reg_order)
    else:
        T, rinfo = reuse.transform, reuse.info["registration"]
    S, smask, svar = resample(sci.data, T, ref.shape, kind=cfg.interp, mask=sci.mask, var=sci.var)
    times["registration"] = time.time() - t
    mask = smask | ref.mask

    # ---- PSFs on the common grid
    stars = ref.meta["cat"].loc[rinfo["ia"]]
    stars = select_psf_stars(stars, ref.shape, cfg.psf_half, iso_radius=20)
    try:
        Psci, _ = build_epsf(S, stars, cfg.psf_half, mask)
    except RuntimeError:
        Psci = ref.meta["psf"]
    fw_s, fw_r = psf_fwhm(Psci), ref.meta["fwhm"]
    zp_s, zp_r = sci.zp, ref.zp
    info = dict(registration={k: v for k, v in rinfo.items()}, fwhm_sci=fw_s, fwhm_ref=fw_r,
                n_cr=sci.meta["n_cr"], n_sci_sources=len(sci.meta["cat"]))

    # ---- PSF matching + subtraction
    t = time.time()
    conv_sci = (fw_s < fw_r) if cfg.direction == "auto" else (cfg.direction == "sci")
    info["convolved"] = "science" if conv_sci else "reference"
    sol = None
    if cfg.method == "naive":
        scale = 10 ** (-0.4 * (zp_r - zp_s))          # bring the science to ref units
        D = S * np.float32(scale) - ref.data
        varD = svar * np.float32(scale ** 2) + ref.var
        PD, zp = ref.meta["psf"], zp_r
    elif cfg.method == "al":
        src, tgt = (S, ref.data) if conv_sci else (ref.data, S)
        vs, vt = (svar, ref.var) if conv_sci else (ref.var, svar)
        sig_s = (fw_s if conv_sci else fw_r) / 2.3548
        sig_t = (fw_r if conv_sci else fw_s) / 2.3548
        sigma_k = np.sqrt(max(sig_t ** 2 - sig_s ** 2, 0.1))
        basis = make_basis(cfg.basis, sigma_k, max(fw_s, fw_r), degrees=cfg.degrees,
                           half=int(max(7, np.ceil(cfg.kernel_half_fwhm * max(fw_s, fw_r)))))
        if reuse is not None and reuse_kernel and reuse.kernel is not None:
            sol = reuse.kernel
        else:
            stamps = select_stamps(ref.meta["cat"], sci.meta["cat"], rinfo["ia"], rinfo["ib"],
                                   ref.shape, mask, n=cfg.n_stamps)
            fixed = None
            if cfg.norm == "aperture":
                fixed, nrat = aperture_flux_ratio(src, tgt, stamps, mask, cfg.norm_radius)
                info["aperture_ratio"], info["n_aperture_stars"] = fixed, nrat
            sol = fit_kernel(src, tgt, vs + vt, stamps, basis, mask=mask,
                             spatial_deg=cfg.spatial_deg, bkg_deg=cfg.bkg_deg,
                             fixed_norm=fixed)
        conv = sol.apply(np.where(mask, 0, src))
        Kc = sol.kernel_at(ref.shape[1] / 2, ref.shape[0] / 2)
        vconv = fftconvolve(vs, (Kc ** 2).astype(np.float32), mode="same").astype(np.float32)
        if conv_sci:
            D, varD, PD, zp = conv - tgt, vconv + vt, ref.meta["psf"], zp_r
        else:
            D, varD, PD, zp = tgt - conv, vconv + vt, Psci, zp_s
        mask = mask | dilate(smask if conv_sci else ref.mask, basis.half)
        info["kernel_scale"] = sol.photometric_scale()
        info["n_stamps"] = int(len(sol.stamps_used))
        info["stamp_chi2_median"] = float(np.median(sol.stamp_chi2))
    elif cfg.method == "zogy":
        from .zogy import zogy
        # flux zero-points F_n/F_r: the large-aperture flux ratio of matched stars
        # (same reasoning as the AL kernel normalisation), else the header zero-points
        Fn = 10 ** (-0.4 * (zp_r - zp_s))
        if cfg.norm == "aperture":
            stamps = select_stamps(ref.meta["cat"], sci.meta["cat"], rinfo["ia"], rinfo["ib"],
                                   ref.shape, mask, n=cfg.n_stamps)
            rat, _ = aperture_flux_ratio(S, ref.data, stamps, mask, cfg.norm_radius)
            if rat:
                Fn = 1.0 / rat                       # science flux per unit reference flux
            info["aperture_ratio"] = rat
        sn = robust_std(S[~mask][::5])
        sr = robust_std(ref.data[~mask][::5])
        z = zogy(S, ref.data, Psci, ref.meta["psf"], sn, sr, Fn=Fn, Fr=1.0, mask=mask,
                 psf_half=cfg.psf_half)
        D, PD = z["D"], z["PD"]
        varD = np.ones_like(D)                        # D has unit-variance white noise
        zp = zp_r + 2.5 * np.log10(z["FD"])          # D is in units of F_D
        info["zogy_FD"] = float(z["FD"])
    else:
        raise ValueError(cfg.method)
    times["psf_match+subtract"] = time.time() - t

    # ---- matched-filter detection
    t = time.time()
    snr, fmap, emap, escale = matched_filter_snr(D, varD, PD, mask)
    if cfg.method == "zogy":
        snr = z["Scorr"]
    info["snr_empirical_scale"] = escale
    info["psf_fwhm_D"] = psf_fwhm(PD)
    pk = find_peaks(snr, cfg.snr_thresh, mask=mask)
    cands = measure_candidates(pk, D, varD, PD, psf_fwhm(PD), ref.wcs, zp, escale)
    times["detection"] = time.time() - t
    times["total"] = time.time() - t0
    info["times"] = times
    info["n_cands"] = len(cands)
    info["diff_rms"] = robust_std(D[~mask][::5])
    if verbose:
        print(f"  [{cfg.method}/{cfg.interp}] conv={info['convolved']} fwhm s/r="
              f"{fw_s:.2f}/{fw_r:.2f} reg rms={rinfo['rms']:.3f}px n={rinfo['n_match']} "
              f"cands={len(cands)} ({times['total']:.0f}s)")
    return Result(D=D, var=varD, mask=mask, snr=snr, psf=PD, zp=zp, cands=cands,
                  sci_res=S, ref=ref, sci=sci, transform=T, kernel=sol, info=info)
