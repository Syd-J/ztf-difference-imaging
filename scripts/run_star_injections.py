"""Variable-star injections: brighten or dim *existing* stars.

Random-sky injections only teach the classifier what a hostless brightening
looks like, so it learns that any residual on top of a star is a bogus
subtraction artefact and rejects real variable stars.  Here a PSF-shaped
flux change of either sign is applied at the position of real, unsaturated
stars in the raw science image (dimming is capped at 80% of the star's flux),
the chain is re-run, and recovered changes become additional positives.

Usage: python scripts/run_star_injections.py --data DATA --target m101 --epoch E [--rounds 2]
"""
import argparse, gc, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ztfdia.pipeline import Config, prepare_reference, run_epoch
from ztfdia.psf import select_psf_stars, build_epsf, fourier_shift
from ztfdia.evaluate import sky_match
from targets import TARGETS
import run_survey_helpers as H

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--target", default="m101")
ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--n", type=int, default=250)
args = ap.parse_args()
t = TARGETS[args.target]
D = os.path.join(args.data, args.target)
O = os.path.join(os.path.dirname(__file__), "..", "results", args.target)
pre = f"ztf_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_q{t['qid']}"
base = f"{D}/ztf_{args.epoch}_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_o_q{t['qid']}"
cfg = Config()
ref = prepare_reference(f"{D}/{pre}_refimg.fits", f"{D}/{pre}_refunc.fits", cfg)
res = run_epoch(base + "_sciimg.fits", base + "_mskimg.fits", ref, cfg, verbose=False)
sci = res.sci
Psci, _ = build_epsf(sci.data, select_psf_stars(sci.meta["cat"], sci.shape, 12), 12, sci.mask)
cat = sci.meta["cat"]
star_mag = sci.zp - 2.5 * np.log10(cat.flux.clip(lower=1))
pool = cat[(~cat.flag_sat) & (~cat.flag_mask) & (star_mag > 14.5) & (star_mag < 20.5) &
           (cat.b / cat.a > 0.6) & (cat.xwin > 40) & (cat.xwin < sci.shape[1] - 40) &
           (cat.ywin > 40) & (cat.ywin < sci.shape[0] - 40)]
h = Psci.shape[0] // 2
for r in range(args.rounds):
    rng = np.random.default_rng(500 + r)
    sel = pool.sample(min(args.n, len(pool)), random_state=int(rng.integers(1 << 30)))
    fstar = sel.flux.values
    dmag = rng.uniform(18.0, 21.5, len(sel))
    dflux = 10 ** (-0.4 * (dmag - sci.zp))
    sign = rng.choice([-1, 1], len(sel))
    dflux = np.where(sign < 0, np.minimum(dflux, 0.8 * fstar), dflux)
    tab = pd.DataFrame(dict(x_sci=sel.xwin.values, y_sci=sel.ywin.values, sign_in=sign,
                            dflux=dflux, mag_in=sci.zp - 2.5 * np.log10(dflux)))

    def inject(data, frame, tab=tab, seed=r):
        g = np.random.default_rng(seed)
        out = data.astype(np.float32).copy()
        for x, y, s, f in zip(tab.x_sci, tab.y_sci, tab.sign_in, tab.dflux):
            ix, iy = int(round(x)), int(round(y))
            P = np.clip(fourier_shift(Psci, x - ix, y - iy), 0, None)
            P /= P.sum()
            add = g.poisson(f * frame.gain * P) / frame.gain if s > 0 else -f * P
            out[iy - h:iy + h + 1, ix - h:ix + h + 1] += add.astype(np.float32)
        return out
    resi = run_epoch(base + "_sciimg.fits", base + "_mskimg.fits", ref, cfg, inject=inject,
                     reuse=res, verbose=False)
    sky = sci.wcs.pixel_to_world(tab.x_sci.values, tab.y_sci.values)
    tab["ra"], tab["dec"] = sky.ra.deg, sky.dec.deg
    c = resi.cands
    found = np.zeros(len(tab), bool)
    recs = []
    for s in (-1, 1):
        m = (tab.sign_in == s).values
        cs = c[c.sign == s]
        jj, _ = sky_match(tab.ra.values[m], tab.dec.values[m], cs.ra.values, cs.dec.values, 1.5)
        found[np.flatnonzero(m)[jj >= 0]] = True
        rec = cs.iloc[jj[jj >= 0]].copy()
        rec["mag_in"] = tab.mag_in.values[m][jj >= 0]
        recs.append(rec)
    tab["found"] = found
    rec = pd.concat(recs).reset_index(drop=True)
    f = H.features(resi, rec, ref)
    rec = pd.concat([rec, f], axis=1)
    rec["epoch"], rec["round"], rec["kind"] = args.epoch, r, "star"
    rec.to_csv(f"{O}/{args.epoch}_injstar{r}_recovered.csv", index=False)
    np.save(f"{O}/{args.epoch}_injstar{r}_cutouts.npy", H.cutouts(resi, rec))
    tab.to_csv(f"{O}/{args.epoch}_injstar{r}_table.csv", index=False)
    print(f"round {r}: recovered {found.sum()}/{len(tab)} "
          f"(brighten {found[tab.sign_in > 0].mean():.2f}, dim {found[tab.sign_in < 0].mean():.2f})", flush=True)
    del resi
    gc.collect()
