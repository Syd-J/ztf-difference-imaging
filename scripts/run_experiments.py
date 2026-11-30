"""Controlled experiments on one epoch: each configuration changes ONE
pipeline choice relative to the baseline and is scored on

  * residual RMS (in sigma) at the positions of bright, isolated stars,
  * number of 5-sigma candidates (almost all are subtraction artefacts),
  * recovery of the real ZTF alerts (drb > 0.5),
  * detection efficiency of a fixed set of injected sources (m50).

Usage: python scripts/run_experiments.py --data DATA --target m101 --epoch 20250618326181
"""
import argparse, gc, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ztfdia.pipeline import Config, prepare_reference, run_epoch
from ztfdia.io import read_alerts
from ztfdia.psf import select_psf_stars, build_epsf
from ztfdia.inject import make_injection_table, make_injector, fit_completeness
from ztfdia.evaluate import sky_match, precision_recall
from targets import TARGETS

CONFIGS = [
    ("baseline", {}),
    ("interp_nearest", dict(interp="nearest")),
    ("interp_bilinear", dict(interp="bilinear")),
    ("interp_bicubic", dict(interp="bicubic")),
    ("reg_affine", dict(reg_order=1)),
    ("basis_gauss1", dict(basis="gauss1")),
    ("basis_delta", dict(basis="delta")),
    ("kernel_spatially_constant", dict(spatial_deg=0)),
    ("norm_free_fit", dict(norm="fit")),
    ("bkg_mesh64", dict(sub_bkg="mesh", norm="fit")),
    ("direction_flipped", dict(direction="flip")),
    ("method_naive", dict(method="naive")),
    ("method_zogy", dict(method="zogy")),
]
REUSE_TRANSFORM = {"interp_nearest", "interp_bilinear", "interp_bicubic", "basis_gauss1",
                   "basis_delta", "kernel_spatially_constant", "norm_free_fit",
                   "direction_flipped", "method_naive", "method_zogy"}

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--target", default="m101")
ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--only", nargs="*", default=None)
ap.add_argument("--n-inject", type=int, default=300)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "experiments"))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
t = TARGETS[args.target]
D = os.path.join(args.data, args.target)
pre = f"ztf_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_q{t['qid']}"
base = f"{D}/ztf_{args.epoch}_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_o_q{t['qid']}"
alerts = read_alerts(base + "_alerts_ztf.tar.gz")


def star_residual(res, ref):
    """Median over bright isolated stars of the RMS of D/sigma within r <= 4 px."""
    c = ref.meta["cat"]
    c = c[(c.snr > 50) & (c.snr < 3000) & ~c.flag_sat]
    sd = np.sqrt(np.clip(res.var, 1e-6, None)) * res.info["snr_empirical_scale"]
    h = 4
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    disk = np.hypot(xx, yy) <= h
    vals = []
    for x, y in zip(c.xwin, c.ywin):
        ix, iy = int(round(x)), int(round(y))
        if ix < 20 or iy < 20 or ix > res.D.shape[1] - 21 or iy > res.D.shape[0] - 21:
            continue
        sl = (slice(iy - h, iy + h + 1), slice(ix - h, ix + h + 1))
        if res.mask[sl].any():
            continue
        vals.append(np.sqrt(np.mean((res.D[sl] / sd[sl])[disk] ** 2)))
    return float(np.median(vals)), len(vals)


rows = []
ref_cache = {}
baseline = None
inj_tab = None
for name, kw in CONFIGS:
    if args.only and name not in args.only:
        continue
    outf = f"{args.out}/{args.epoch}_{name}.json"
    if os.path.exists(outf) and name != "baseline":
        rows.append(json.load(open(outf)))
        continue
    t0 = time.time()
    kw = dict(kw)
    if kw.get("direction") == "flip":       # convolve the *other* image than auto would
        kw["direction"] = "pending"
    cfg = Config(**{k: v for k, v in kw.items() if k != "direction"})
    key = (cfg.sub_bkg, cfg.sat_frac)
    if key not in ref_cache:
        ref_cache.clear()
        gc.collect()
        ref_cache[key] = prepare_reference(f"{D}/{pre}_refimg.fits", f"{D}/{pre}_refunc.fits", cfg)
    ref = ref_cache[key]
    if kw.get("direction") == "pending":
        cfg.direction = "ref" if baseline.info["convolved"] == "science" else "sci"
    reuse = baseline if (name in REUSE_TRANSFORM and baseline is not None) else None
    try:
        res = run_epoch(base + "_sciimg.fits", base + "_mskimg.fits", ref, cfg,
                        reuse=reuse, reuse_kernel=False)
    except Exception as e:  # noqa: BLE001
        print(name, "FAILED", e, flush=True)
        continue
    if name == "baseline":
        baseline = res
        sci = res.sci
        Psci, _ = build_epsf(sci.data, select_psf_stars(sci.meta["cat"], sci.shape, 12), 12, sci.mask)
        inj_tab = make_injection_table(sci.shape, args.n_inject, mag_range=(18.0, 22.5),
                                       rng=np.random.default_rng(7))
        injector = make_injector(inj_tab, Psci, sci.zp, sci.gain, seed=3)
        sky = sci.wcs.pixel_to_world(inj_tab.x_sci.values, inj_tab.y_sci.values)
        inj_tab["ra"], inj_tab["dec"] = sky.ra.deg, sky.dec.deg
    srms, nst = star_residual(res, ref)
    pr = precision_recall(res.cands, alerts)
    # injection run with this configuration (its own transform/kernel reused)
    resi = run_epoch(base + "_sciimg.fits", base + "_mskimg.fits", ref, cfg, inject=injector,
                     reuse=res, reuse_kernel=True, verbose=False)
    pos = resi.cands[resi.cands.sign > 0]
    jj, _ = sky_match(inj_tab.ra.values, inj_tab.dec.values, pos.ra.values, pos.dec.values, 1.5)
    xr, yr = ref.wcs.world_to_pixel_values(inj_tab.ra.values, inj_tab.dec.values)
    onm = resi.mask[np.clip(np.round(yr).astype(int), 0, ref.shape[0] - 1),
                    np.clip(np.round(xr).astype(int), 0, ref.shape[1] - 1)]
    found = (jj >= 0)[~onm]
    tab, (e0, m50, w) = fit_completeness(inj_tab.mag_in.values[~onm], found,
                                         bins=np.arange(18.0, 22.51, 0.5))
    row = dict(name=name, epoch=args.epoch, star_resid_rms=srms, n_stars=nst,
               n_cands=len(res.cands), n_pos=int((res.cands.sign > 0).sum()),
               n_neg=int((res.cands.sign < 0).sum()), recall=pr["recall"],
               n_real=pr["n_real_alerts"], m50=m50, eps0=e0, width=w,
               eff_bright=float(found[inj_tab.mag_in.values[~onm] < 20].mean()),
               diff_rms=res.info["diff_rms"], escale=res.info["snr_empirical_scale"],
               stamp_chi2=res.info.get("stamp_chi2_median"), kernel_scale=res.info.get("kernel_scale"),
               convolved=res.info["convolved"], reg_rms=res.info["registration"]["rms"],
               t_total=res.info["times"]["total"], wall=time.time() - t0)
    json.dump(row, open(outf, "w"), default=float, indent=1)
    rows.append(row)
    # small crops for a figure: around the SN and around a bright star field
    xs, ys = ref.wcs.world_to_pixel_values(t["sn"][1], t["sn"][2])
    sd = np.sqrt(np.clip(res.var, 1e-6, None)) * res.info["snr_empirical_scale"]
    crop = lambda a, x, y, h=60: a[int(y) - h:int(y) + h, int(x) - h:int(x) + h]
    np.savez_compressed(f"{args.out}/{args.epoch}_{name}_crops.npz",
                        sn=crop(res.D / sd, xs, ys), field=crop(res.D / sd, 2300, 560, 100))
    print(f"{name:28s} star_rms={srms:6.2f} cands={len(res.cands):6d} recall={pr['recall']} "
          f"m50={m50:.2f} ({time.time() - t0:.0f}s)", flush=True)
    if name != "baseline":
        del res
    del resi
    gc.collect()
pd.DataFrame(rows).to_csv(f"{args.out}/{args.epoch}_summary.csv", index=False)
print("ALL DONE", flush=True)
