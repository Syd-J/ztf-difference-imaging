"""Process every epoch of a target: subtraction, detection, features,
alert cross-match, synthetic injection rounds, ZTF-production baseline,
and forced photometry at the showcase transient.

Usage: python scripts/run_survey.py --data DATA --target m101 [--rounds 2 --n-inject 250]
Outputs go to results/<target>/.
"""
import argparse, gc, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from astropy.io import fits
from astropy.wcs import WCS
from ztfdia.pipeline import Config, prepare_reference, run_epoch
from ztfdia.io import read_alerts, load_ztf_mask
from ztfdia.psf import select_psf_stars, build_epsf, psf_fwhm
from ztfdia.inject import make_injection_table, make_injector
from ztfdia.realbogus import compute_features
from ztfdia.evaluate import sky_match, precision_recall
from ztfdia.subtract import matched_filter_snr, find_peaks, measure_candidates, psf_photometry
from targets import TARGETS

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
ap.add_argument("--target", required=True)
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--n-inject", type=int, default=250)
ap.add_argument("--epochs", nargs="*", default=None)
args = ap.parse_args()

t = TARGETS[args.target]
D = os.path.join(args.data, args.target)
O = os.path.join(args.out, args.target)
os.makedirs(O, exist_ok=True)
cfg = Config()
pre = f"ztf_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_q{t['qid']}"
ref = prepare_reference(f"{D}/{pre}_refimg.fits", f"{D}/{pre}_refunc.fits", cfg)
print(f"reference: fwhm={ref.meta['fwhm']:.2f}px, {len(ref.meta['cat'])} sources, "
      f"{ref.meta['n_psf_stars']} PSF stars", flush=True)
np.save(f"{O}/ref_psf.npy", ref.meta["psf"])
CUT = 10


def cutouts(res, c):
    """21x21 stamps of D/sigma, science (resampled) and reference."""
    if len(c) == 0:
        return np.zeros((0, 3, 2 * CUT + 1, 2 * CUT + 1), np.float32)
    ny, nx = res.D.shape
    ix = np.clip(np.round(c.x.values).astype(int), CUT, nx - CUT - 1)
    iy = np.clip(np.round(c.y.values).astype(int), CUT, ny - CUT - 1)
    off = np.arange(-CUT, CUT + 1)
    g = lambda a: a[(iy[:, None] + off)[:, :, None], (ix[:, None] + off)[:, None, :]]
    sd = np.sqrt(np.clip(res.var, 1e-6, None)) * res.info["snr_empirical_scale"]
    return np.stack([g(res.D / sd), g(res.sci_res), g(res.ref.data)], 1).astype(np.float32)


def features(res, c):
    return compute_features(c, res.D, res.var, res.mask, res.psf, res.info["psf_fwhm_D"],
                            res.info["snr_empirical_scale"], ref.data, ref.bkg_rms,
                            ref.meta["cat"], ref.zp)


epochs = [int(e) for e in (args.epochs or t["epochs"])]
for ffd in epochs:
    base = f"{D}/ztf_{ffd}_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_o_q{t['qid']}"
    if not os.path.exists(base + "_sciimg.fits"):
        print("missing", ffd, flush=True)
        continue
    if os.path.exists(f"{O}/{ffd}_summary.json"):
        print("done already", ffd, flush=True)
        continue
    print(f"== {ffd}", flush=True)
    t0 = time.time()
    res = run_epoch(base + "_sciimg.fits", base + "_mskimg.fits", ref, cfg)
    c = res.cands
    f = features(res, c)
    c = pd.concat([c, f], axis=1)
    c["epoch"] = ffd
    c["jd"] = float(res.sci.header.get("OBSJD", np.nan))
    # ---- alert cross-match
    al = read_alerts(base + "_alerts_ztf.tar.gz") if os.path.exists(base + "_alerts_ztf.tar.gz") \
        else pd.DataFrame(columns=["ra", "dec", "drb"])
    al.to_csv(f"{O}/{ffd}_alerts.csv", index=False)
    j, d = sky_match(c.ra.values, c.dec.values, al.ra.values, al.dec.values, 1.5)
    c["alert_idx"], c["alert_sep"] = j, np.where(j >= 0, d, np.nan)
    for k in ["objectId", "drb", "magpsf", "isdiffpos", "ssdistnr", "sgscore1", "distpsnr1"]:
        c["alert_" + k] = np.where(j >= 0, al[k].values[np.clip(j, 0, None)] if len(al) else None, None)
    pr = precision_recall(c, al)
    c.to_csv(f"{O}/{ffd}_cands.csv", index=False)
    np.save(f"{O}/{ffd}_cutouts.npy", cutouts(res, c))
    # ---- forced photometry at the showcase transient
    forced = {}
    if "sn" in t:
        name, ra0, dec0 = t["sn"]
        xr, yr = ref.wcs.world_to_pixel_values(ra0, dec0)
        fl, fe = psf_photometry(res.D, res.var, res.psf, [float(xr)], [float(yr)],
                                res.info["snr_empirical_scale"])
        forced = dict(name=name, flux=float(fl[0]), flux_err=float(fe[0]), zp=res.zp,
                      mag=float(res.zp - 2.5 * np.log10(max(fl[0], 1e-9))) if fl[0] > 0 else None)
    # ---- ZTF production difference image as an external baseline
    prod = {}
    try:
        dimg = fits.open(base + "_scimrefdiffimg.fits.fz")[1]
        Dp = dimg.data.astype(np.float32)
        wp = WCS(dimg.header)
        mp = ~np.isfinite(Dp) | (Dp == 0) | load_ztf_mask(base + "_mskimg.fits")
        Pp = fits.getdata(base + "_diffimgpsf.fits").astype(np.float64)
        Pp = np.clip(Pp, 0, None)
        Pp /= Pp.sum()
        Dp = np.nan_to_num(Dp)
        snr_p, fm, em, es = matched_filter_snr(Dp, np.ones_like(Dp), Pp, mp)
        pk = find_peaks(snr_p, cfg.snr_thresh, mask=mp)
        cp = measure_candidates(pk, Dp, np.ones_like(Dp), Pp, psf_fwhm(Pp), wp,
                                float(dimg.header.get("MAGZP", res.sci.zp)), es)
        prod = precision_recall(cp, al)
        cp.to_csv(f"{O}/{ffd}_prod_cands.csv", index=False)
        del Dp, snr_p, fm, em, mp
    except Exception as e:  # noqa: BLE001
        prod = dict(error=str(e))
    # ---- injections (registration and kernel reused; full re-processing otherwise)
    sci = res.sci
    st = select_psf_stars(sci.meta["cat"], sci.shape, cfg.psf_half)
    Psci, _ = build_epsf(sci.data, st, cfg.psf_half, sci.mask)
    inj_all = []
    for r in range(args.rounds):
        rng = np.random.default_rng(1000 * r + ffd % 997)
        tab = make_injection_table(sci.shape, args.n_inject, rng=rng)
        resi = run_epoch(base + "_sciimg.fits", base + "_mskimg.fits", ref, cfg,
                         inject=make_injector(tab, Psci, sci.zp, sci.gain, seed=r),
                         reuse=res, verbose=False)
        sky = sci.wcs.pixel_to_world(tab.x_sci.values, tab.y_sci.values)
        tab["ra"], tab["dec"] = sky.ra.deg, sky.dec.deg
        xr, yr = ref.wcs.world_to_pixel(sky)
        xi = np.clip(np.round(xr).astype(int), 0, ref.shape[1] - 1)
        yi = np.clip(np.round(yr).astype(int), 0, ref.shape[0] - 1)
        tab["x_ref"], tab["y_ref"] = xr, yr
        tab["on_mask"] = resi.mask[yi, xi]
        tab["ref_sb"] = ref.data[yi, xi] / ref.bkg_rms[yi, xi]
        ci = resi.cands
        pos = ci[ci.sign > 0]
        jj, dd = sky_match(tab.ra.values, tab.dec.values, pos.ra.values, pos.dec.values, 1.5)
        tab["found"] = jj >= 0
        tab["snr_out"] = np.where(jj >= 0, pos.snr.values[np.clip(jj, 0, None)] if len(pos) else 0, np.nan)
        tab["mag_out"] = np.where(jj >= 0, pos.mag.values[np.clip(jj, 0, None)] if len(pos) else 0, np.nan)
        tab["sep"] = np.where(jj >= 0, dd, np.nan)
        tab["round"] = r
        tab["epoch"] = ffd
        # features of recovered injections = positive training examples
        rec = pos.iloc[jj[jj >= 0]].copy()
        if len(rec):
            fr = features(resi, rec.reset_index(drop=True))
            rec = pd.concat([rec.reset_index(drop=True), fr], axis=1)
            rec["mag_in"] = tab.mag_in.values[jj >= 0]
            rec["epoch"] = ffd
            rec["round"] = r
            rec.to_csv(f"{O}/{ffd}_inj{r}_recovered.csv", index=False)
            np.save(f"{O}/{ffd}_inj{r}_cutouts.npy", cutouts(resi, rec))
        inj_all.append(tab)
        del resi
        gc.collect()
    inj = pd.concat(inj_all, ignore_index=True)
    inj.to_csv(f"{O}/{ffd}_injections.csv", index=False)
    info = {k: v for k, v in res.info.items() if k != "registration"}
    reg = res.info["registration"]
    info["registration"] = {k: v for k, v in reg.items() if k not in ("ia", "ib")}
    summary = dict(epoch=ffd, header=dict(SEEING=res.sci.header.get("SEEING"),
                   MAGZP=res.sci.zp, MAGLIM=res.sci.header.get("MAGLIM"),
                   OBSJD=res.sci.header.get("OBSJD")), info=info, alerts=pr,
                   production=prod, forced=forced, n_alerts=len(al),
                   inj_eff_unmasked=float(inj[~inj.on_mask].found.mean()),
                   wall=time.time() - t0)
    json.dump(summary, open(f"{O}/{ffd}_summary.json", "w"), default=float, indent=1)
    # kernel at a 3x3 grid of positions, stamp centres, and full-res crops at the transient
    if res.kernel is not None:
        ny, nx = res.D.shape
        ks = np.array([[res.kernel.kernel_at(nx * (i + 0.5) / 3, ny * (j + 0.5) / 3)
                        for i in range(3)] for j in range(3)])
        np.savez(f"{O}/{ffd}_kernel.npz", kernels=ks, stamps=res.kernel.stamps_used,
                 chi2=res.kernel.stamp_chi2)
    if "sn" in t:
        xs, ys = ref.wcs.world_to_pixel_values(t["sn"][1], t["sn"][2])
        h = 120
        cr = lambda a: a[int(ys) - h:int(ys) + h, int(xs) - h:int(xs) + h]
        sd = np.sqrt(np.clip(res.var, 1e-6, None)) * res.info["snr_empirical_scale"]
        np.savez_compressed(f"{O}/{ffd}_sncrop.npz", S=cr(res.sci_res), R=cr(ref.data),
                            D=cr(res.D / sd), snr=cr(res.snr), x0=xs - int(xs) + h, y0=ys - int(ys) + h)
    # histogram of the normalised matched-filter map (noise model validation)
    v = res.snr[~res.mask][::3]
    hist, edges = np.histogram(v, bins=np.linspace(-8, 8, 161))
    np.savez(f"{O}/{ffd}_snrhist.npz", hist=hist, edges=edges)
    if ffd == epochs[0] or ffd == 20250618326181:
        # save crops/maps for figures
        np.savez_compressed(f"{O}/{ffd}_maps.npz", D=res.D[::2, ::2], snr=res.snr[::2, ::2],
                            mask=res.mask[::2, ::2], S=res.sci_res[::2, ::2], R=ref.data[::2, ::2])
    print(f"   alerts {pr} | prod {prod} | eff {summary['inj_eff_unmasked']:.2f} "
          f"| {summary['wall']:.0f}s", flush=True)
    del res, c
    gc.collect()
print("ALL DONE", flush=True)
