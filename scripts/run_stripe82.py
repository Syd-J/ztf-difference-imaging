"""SDSS Stripe 82: multi-epoch run of the same pipeline (the proposal's
complementary dataset).

* the best-seeing run is the reference; every other run is a science epoch
  (r band), and the g frame of the same scan (taken ~5 min later) is the
  same-night companion used to separate moving from stationary sources;
* truth comes from SDSS's own per-run PSF photometry: catalogued sources
  whose flux changed by > 5 sigma and > 0.1 mag, sources present in only one
  of the two runs, and SDSS's measured velocities for moving objects;
* real-bogus: boosted trees trained on injections (positives) and all
  candidates of the *other* half of the epochs (negatives) -- the truth
  catalogue is never used for training;
* forced photometry on every epoch's difference image gives light curves.

Usage: python scripts/run_stripe82.py --data DATA/s82   (after the query/download step,
       which this script also performs if the files are missing)
"""
import argparse, gc, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from ztfdia import sdss
from ztfdia.pipeline import Config, prepare_reference, run_epoch
from ztfdia.psf import select_psf_stars, build_epsf, fourier_shift
from ztfdia.inject import make_injection_table, make_injector, fit_completeness
from ztfdia.evaluate import sky_match, astrometric_offsets, robust_sigma
from ztfdia.subtract import psf_photometry
from ztfdia.realbogus import FEATURES, GradientBoostedTrees, auc
from ztfdia.categorize import categorize
import run_survey_helpers as H

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "s82"))
ap.add_argument("--epochs", type=int, default=99)
ap.add_argument("--inject-epochs", type=int, default=4)
ap.add_argument("--ra", type=float, default=320.81)
ap.add_argument("--dec", type=float, default=-0.106)
args = ap.parse_args()
D, O = args.data, args.out
os.makedirs(O, exist_ok=True)
CLEAN = 0x40000 | 0x2 | 0x4            # SATURATED | BRIGHT | EDGE

# ------------------------------------------------------------------ data
fpath = f"{D}/north_fields.csv"
if not os.path.exists(fpath):
    q = (f"select run,camcol,field,ra,dec,mjd_r,psfWidth_r,quality from Field where camcol=3 "
         f"and ra between {args.ra - 0.05} and {args.ra + 0.05} and dec between {args.dec - 0.1} "
         f"and {args.dec + 0.1}")
    sdss.sql(q).sort_values("psfWidth_r").to_csv(fpath, index=False)
fields = pd.read_csv(fpath).sort_values("psfWidth_r").reset_index(drop=True)
ref_row, sci_rows = fields.iloc[0], fields.iloc[1:].sort_values("mjd_r").head(args.epochs)
paths = {}
for _, r in fields.iterrows():
    for b in "rg":
        fr = sdss.download_frame(int(r.run), 3, int(r.field), b, D)
        img = f"{D}/s82_{int(r.run)}_{b}_sciimg.fits"
        unc = f"{D}/s82_{int(r.run)}_{b}_refunc.fits" if r.run == ref_row.run else None
        if not os.path.exists(img):
            sdss.convert_frame(fr, img, b, r.psfWidth_r, out_unc=unc)
        paths[(int(r.run), b)] = (img, unc)
cpath = f"{D}/photoobj.csv"
if not os.path.exists(cpath):
    sdss.photoobj(list(zip(fields.run.astype(int), fields.field.astype(int)))).to_csv(cpath, index=False)
cat = pd.read_csv(cpath)
cat = cat[(cat["flags"].astype(np.int64) & CLEAN) == 0]

cfg = Config()
refs = {b: prepare_reference(*paths[(int(ref_row.run), b)], cfg) for b in "rg"}
R0 = refs["r"]
print(f"reference run {int(ref_row.run)}: fwhm {R0.meta['fwhm']:.2f}px, "
      f"{len(R0.meta['cat'])} sources", flush=True)
fl = lambda m: 10 ** (-0.4 * (np.asarray(m) - 22.5))          # nanomaggies


def truth_for(run, res):
    """Catalogue-level changes between this run and the reference run."""
    cs, cr = cat[cat.run == run], cat[cat.run == int(ref_row.run)]

    def inside(t):
        x, y = R0.wcs.world_to_pixel_values(t.ra.values, t.dec.values)
        xi, yi = np.round(x).astype(int), np.round(y).astype(int)
        ok = (xi > 20) & (yi > 20) & (xi < R0.shape[1] - 20) & (yi < R0.shape[0] - 20)
        ok[ok] &= ~res.mask[yi[ok], xi[ok]]
        return t[ok]
    cs, cr = inside(cs), inside(cr)
    j, _ = sky_match(cs.ra.values, cs.dec.values, cr.ra.values, cr.dec.values, 1.0)
    m = j >= 0
    a, b = cs[m], cr.iloc[j[m]]
    fa, fb = fl(a.psfMag_r.values), fl(b.psfMag_r.values)
    ea, eb = a.psfMagErr_r.values * fa / 1.0857, b.psfMagErr_r.values * fb / 1.0857
    sig = np.abs(fa - fb) / np.sqrt(ea ** 2 + eb ** 2 + (0.03 * np.maximum(fa, fb)) ** 2)
    dm = a.psfMag_r.values - b.psfMag_r.values
    # point sources only (type 6 in both runs): PSF magnitudes of galaxies change with seeing
    pt = (a["type"].values == 6) & (b["type"].values == 6)
    var = pt & (sig > 5) & (np.abs(dm) > 0.1) & (np.minimum(a.psfMag_r.values, b.psfMag_r.values) < 21.5)
    rows = [pd.DataFrame(dict(ra=a.ra.values[var], dec=a.dec.values[var], kind="variable",
                              sign=np.sign(fa - fb)[var], dflux=(fa - fb)[var], dmag=dm[var],
                              mag=a.psfMag_r.values[var]))]
    jr, _ = sky_match(cr.ra.values, cr.dec.values, cs.ra.values, cs.dec.values, 2.0)
    # appeared / disappeared point sources, well above either run's detection limit
    new = cs[(sky_match(cs.ra.values, cs.dec.values, cr.ra.values, cr.dec.values, 2.0)[0] < 0)
             & (cs.psfMag_r < 21.0) & (cs["type"] == 6)]
    gone = cr[(jr < 0) & (cr.psfMag_r < 20.5) & (cr["type"] == 6)]
    rows.append(pd.DataFrame(dict(ra=new.ra.values, dec=new.dec.values, kind="new", sign=1.0,
                                  dflux=fl(new.psfMag_r), dmag=-9.0, mag=new.psfMag_r.values)))
    rows.append(pd.DataFrame(dict(ra=gone.ra.values, dec=gone.dec.values, kind="gone", sign=-1.0,
                                  dflux=-fl(gone.psfMag_r), dmag=9.0, mag=gone.psfMag_r.values)))
    t = pd.concat(rows, ignore_index=True)
    v = np.hypot(cs.rowv, cs.colv)
    ve = np.hypot(cs.rowvErr, cs.colvErr)
    mv = cs[(v > 0.05) & (v / np.clip(ve, 1e-6, None) > 3) & (cs.psfMag_r < 21.5)]
    jm, _ = sky_match(t.ra.values, t.dec.values, mv.ra.values, mv.dec.values, 1.5)
    t["moving"] = jm >= 0
    return t


def star_injector(sci, Psci, n, seed):
    c = sci.meta["cat"]
    mag = sci.zp - 2.5 * np.log10(c.flux.clip(lower=1))
    pool = c[(~c.flag_sat) & (~c.flag_mask) & (mag > 15) & (mag < 21) & (c.b / c.a > 0.6) &
             (c.xwin > 40) & (c.xwin < sci.shape[1] - 40) & (c.ywin > 40) & (c.ywin < sci.shape[0] - 40)]
    rng = np.random.default_rng(seed)
    sel = pool.sample(min(n, len(pool)), random_state=seed)
    sign = rng.choice([-1, 1], len(sel))
    df = 10 ** (-0.4 * (rng.uniform(18.5, 22.0, len(sel)) - sci.zp))
    df = np.where(sign < 0, np.minimum(df, 0.8 * sel.flux.values), df)
    tab = pd.DataFrame(dict(x_sci=sel.xwin.values, y_sci=sel.ywin.values, sign_in=sign, dflux=df,
                            mag_in=sci.zp - 2.5 * np.log10(df)))
    h = Psci.shape[0] // 2

    def inject(data, frame):
        g = np.random.default_rng(seed)
        out = data.astype(np.float32).copy()
        for x, y, s, f in zip(tab.x_sci, tab.y_sci, tab.sign_in, tab.dflux):
            ix, iy = int(round(x)), int(round(y))
            P = np.clip(fourier_shift(Psci, x - ix, y - iy), 0, None)
            P /= P.sum()
            out[iy - h:iy + h + 1, ix - h:ix + h + 1] += (
                g.poisson(f * frame.gain * P) / frame.gain if s > 0 else -f * P).astype(np.float32)
        return out
    return tab, inject


# ------------------------------------------------------------- epochs
base_c, pos_rows, inj_rows, truths, stores, summ = [], [], [], {}, {}, []
for k, (_, r) in enumerate(sci_rows.iterrows()):
    run = int(r.run)
    t0 = time.time()
    res = run_epoch(paths[(run, "r")][0], None, R0, cfg, verbose=False)
    resg = run_epoch(paths[(run, "g")][0], None, refs["g"], cfg, verbose=False)
    c = res.cands.copy()
    c = pd.concat([c.reset_index(drop=True), H.features(res, c, R0)], axis=1)
    c["run"], c["mjd"], c["k"] = run, r.mjd_r, k
    c["flux_nmgy"] = c.flux * 10 ** (-0.4 * (res.zp - 22.5))
    gcand = resg.cands
    np.save(f"{O}/{run}_cutouts.npy", H.cutouts(res, c))
    gcand.to_csv(f"{O}/{run}_g_cands.csv", index=False)
    truths[run] = truth_for(run, res)
    stores[run] = dict(D=res.D, var=res.var, psf=res.psf, zp=res.zp,
                       es=res.info["snr_empirical_scale"], mask=res.mask)
    if k < args.inject_epochs:
        sci = res.sci
        Psci, _ = build_epsf(sci.data, select_psf_stars(sci.meta["cat"], sci.shape, 12), 12, sci.mask)
        tab = make_injection_table(sci.shape, 250, mag_range=(18.0, 23.5), rng=np.random.default_rng(k))
        stab, sinj = star_injector(sci, Psci, 150, 100 + k)
        for kind, tb, inj in (("sky", tab, make_injector(tab, Psci, sci.zp, sci.gain, seed=k)),
                              ("star", stab, sinj)):
            ri = run_epoch(paths[(run, "r")][0], None, R0, cfg, inject=inj, reuse=res, verbose=False)
            sky = sci.wcs.pixel_to_world(tb.x_sci.values, tb.y_sci.values)
            tb = tb.assign(ra=sky.ra.deg, dec=sky.dec.deg)
            xr, yr = R0.wcs.world_to_pixel_values(tb.ra.values, tb.dec.values)
            xi = np.clip(np.round(xr).astype(int), 0, R0.shape[1] - 1)
            yi = np.clip(np.round(yr).astype(int), 0, R0.shape[0] - 1)
            tb["on_mask"] = ri.mask[yi, xi] | (xr < 20) | (yr < 20) | (xr > R0.shape[1] - 20) | (yr > R0.shape[0] - 20)
            sg = tb.sign_in.values if "sign_in" in tb else np.ones(len(tb))
            found = np.zeros(len(tb), bool)
            for s in (-1, 1):
                ms = sg == s
                cs = ri.cands[ri.cands.sign == s]
                if ms.any() and len(cs):
                    jj, _ = sky_match(tb.ra.values[ms], tb.dec.values[ms], cs.ra.values, cs.dec.values, 1.5)
                    found[np.flatnonzero(ms)[jj >= 0]] = True
                    rec = cs.iloc[jj[jj >= 0]].reset_index(drop=True)
                    if len(rec):
                        rec = pd.concat([rec, H.features(ri, rec, R0)], axis=1)
                        rec["run"], rec["k"], rec["kind"] = run, k, kind
                        pos_rows.append(rec)
            tb["found"], tb["kind"], tb["run"] = found, kind, run
            inj_rows.append(tb)
            del ri
            gc.collect()
    base_c.append(c)
    t = truths[run]
    summ.append(dict(run=run, mjd=float(r.mjd_r), seeing=float(r.psfWidth_r),
                     convolved=res.info["convolved"], reg_rms=res.info["registration"]["rms"],
                     n_cands=len(c), n_truth=len(t), wall=time.time() - t0))
    print(f"run {run} (k={k}): conv={res.info['convolved']} reg={res.info['registration']['rms']:.3f}px "
          f"cands={len(c)} truth={len(t)} ({time.time() - t0:.0f}s)", flush=True)
    del res, resg
    gc.collect()

C = pd.concat(base_c, ignore_index=True)
P = pd.concat(pos_rows, ignore_index=True)
INJ = pd.concat(inj_rows, ignore_index=True)
INJ.to_csv(f"{O}/injections.csv", index=False)

# -------------------------------------------- real-bogus (epoch folds, no truth used)
C["fold"], P["fold"] = C.k % 2, P.k % 2
C["rb"] = np.nan
fold_auc = []
for f in (0, 1):
    tr_p, tr_n = P[P.fold != f], C[C.fold != f]
    X = np.r_[tr_p[FEATURES].values, tr_n[FEATURES].values].astype(float)
    y = np.r_[np.ones(len(tr_p)), np.zeros(len(tr_n))]
    clf = GradientBoostedTrees().fit(X, y)
    te = C.fold == f
    C.loc[te, "rb"] = clf.predict_proba(C.loc[te, FEATURES].values.astype(float))
    te_p = P[P.fold == f]
    sp = clf.predict_proba(te_p[FEATURES].values.astype(float))
    fold_auc.append(dict(fold=f, tpr_injected_at_0p5=float((sp >= 0.5).mean())))

# ---------------------------------------------------- evaluation vs catalogue
ev, matched = [], []
for run, t in truths.items():
    c = C[C.run == run]
    for lab, cc in (("all", c), ("rb", c[c.rb >= 0.5])):
        found = np.zeros(len(t), bool)
        for s in (-1, 1):
            ms = t.sign.values == s
            cs = cc[cc.sign == s]
            if ms.any() and len(cs):
                jj, _ = sky_match(t.ra.values[ms], t.dec.values[ms], cs.ra.values, cs.dec.values, 1.5)
                found[np.flatnonzero(ms)[jj >= 0]] = True
                if lab == "all":
                    mt = t[ms][jj >= 0].reset_index(drop=True)
                    mc = cs.iloc[jj[jj >= 0]].reset_index(drop=True)
                    matched.append(pd.concat([mt.add_prefix("t_"), mc[["ra", "dec", "flux_nmgy", "snr", "rb"]]], axis=1))
        jc, _ = sky_match(cc.ra.values, cc.dec.values, t.ra.values, t.dec.values, 1.5)
        t[f"found_{lab}"] = found
        ev.append(dict(run=run, sel=lab, n_truth=len(t), n_found=int(found.sum()),
                       n_cands=len(cc), n_cands_true=int((jc >= 0).sum())))
    truths[run] = t
EV = pd.DataFrame(ev)
T = pd.concat([t.assign(run=r) for r, t in truths.items()], ignore_index=True)
M = pd.concat(matched, ignore_index=True)
T.to_csv(f"{O}/truth.csv", index=False)
M.to_csv(f"{O}/matched.csv", index=False)
C.to_csv(f"{O}/candidates_scored.csv", index=False)

# ------------------------------------------------------------- motion
mot = []
for run in truths:
    c = C[(C.run == run) & (C.rb >= 0.5)]
    if not len(c):
        continue
    g = pd.read_csv(f"{O}/{run}_g_cands.csv")
    cats = categorize(c, c, R0.data, R0.bkg_rms, R0.meta["cat"],
                      float(R0.meta["cat"][(R0.meta["cat"].snr > 50) & ~R0.meta["cat"].flag_sat].fwhm.median()),
                      companion=g, r_stat=1.0, r_move=40.0)
    c = pd.concat([c, cats], axis=1)
    t = truths[run]
    jj, _ = sky_match(c.ra.values, c.dec.values, t.ra.values, t.dec.values, 1.5)
    c["truth_kind"] = np.where(jj >= 0, t.kind.values[np.clip(jj, 0, None)], "none")
    c["truth_moving"] = np.where(jj >= 0, t.moving.values[np.clip(jj, 0, None)], False)
    mot.append(c)
CAT = pd.concat(mot, ignore_index=True)
cols = ["run", "mjd", "ra", "dec", "x", "y", "mag", "mag_err", "snr", "sign", "rb", "change",
        "context", "motion", "category", "truth_kind", "truth_moving"]
CAT[cols].to_csv(f"{O}/transient_candidates.csv", index=False, float_format="%.6f")

# --------------------------------------------------------- light curves
srcs = C[C.rb >= 0.5][["x", "y", "run"]].values
groups = []
used = np.zeros(len(srcs), bool)
for i in range(len(srcs)):
    if used[i]:
        continue
    d = np.hypot(srcs[:, 0] - srcs[i, 0], srcs[:, 1] - srcs[i, 1])
    g = (d < 2.0) & ~used
    used |= g
    if len(set(srcs[g, 2])) >= 3:
        groups.append((srcs[g, 0].mean(), srcs[g, 1].mean(), int(len(set(srcs[g, 2])))))
lc_rows = []
for gi, (x, y, nd) in enumerate(groups):
    for run, s in stores.items():
        f, e = psf_photometry(s["D"], s["var"], s["psf"], [x], [y], s["es"])
        k = 10 ** (-0.4 * (s["zp"] - 22.5))
        lc_rows.append(dict(src=gi, x=x, y=y, n_det=nd, run=run,
                            mjd=float(sci_rows[sci_rows.run == run].mjd_r.iloc[0]),
                            dflux=float(f[0] * k), dflux_err=float(e[0] * k)))
LC = pd.DataFrame(lc_rows)
if len(LC):
    sky = R0.wcs.pixel_to_world(LC.x.values, LC.y.values)
    LC["ra"], LC["dec"] = sky.ra.deg, sky.dec.deg
    cr = cat[cat.run == int(ref_row.run)]
    j, _ = sky_match(LC.ra.values, LC.dec.values, cr.ra.values, cr.dec.values, 1.0)
    LC["ref_flux"] = np.where(j >= 0, fl(cr.psfMag_r.values[np.clip(j, 0, None)]), 0.0)
    LC["sdss_mag"] = np.nan
    for run in LC.run.unique():
        cs = cat[cat.run == run]
        m = LC.run == run
        j, _ = sky_match(LC.ra.values[m], LC.dec.values[m], cs.ra.values, cs.dec.values, 1.0)
        LC.loc[m, "sdss_mag"] = np.where(j >= 0, cs.psfMag_r.values[np.clip(j, 0, None)], np.nan)
    tot = LC.ref_flux + LC.dflux
    LC["mag"] = np.where(tot > 0, 22.5 - 2.5 * np.log10(np.clip(tot, 1e-9, None)), np.nan)
LC.to_csv(f"{O}/lightcurves.csv", index=False)

# --------------------------------------------------------------- summary
tab, (e0, m50, w) = fit_completeness(INJ[(INJ.kind == "sky") & ~INJ.on_mask].mag_in.values,
                                     INJ[(INJ.kind == "sky") & ~INJ.on_mask].found.values,
                                     bins=np.arange(18.0, 23.51, 0.25))
tab.to_csv(f"{O}/completeness.csv", index=False)
agg = EV.groupby("sel")[["n_truth", "n_found", "n_cands", "n_cands_true"]].sum()
var_m = M[M.t_kind == "variable"]
dra, ddec = astrometric_offsets(M.ra, M.dec, M.t_ra, M.t_dec)
br = var_m[var_m.snr.abs() > 10]
ratio = br.flux_nmgy / br.t_dflux
Tv = T[T.kind == "variable"]
bins = [0.1, 0.2, 0.3, 0.5, 1.0, 9]
rec_dm = {f"{bins[i]}-{bins[i+1]}": float(Tv[(Tv.dmag.abs() >= bins[i]) & (Tv.dmag.abs() < bins[i + 1])].found_all.mean())
          for i in range(len(bins) - 1)}
mv = CAT[CAT.truth_moving]
lcok = LC.dropna(subset=["sdss_mag", "mag"]) if len(LC) else LC
out = dict(reference=dict(run=int(ref_row.run), seeing=float(ref_row.psfWidth_r)), epochs=summ,
           completeness=dict(eps0=e0, m50=m50, w=w, n=int(((INJ.kind == "sky") & ~INJ.on_mask).sum())),
           star_injection_recovery=float(INJ[(INJ.kind == "star") & ~INJ.on_mask].found.mean()),
           rb_folds=fold_auc,
           totals=agg.to_dict("index"),
           recall_all=float(agg.loc["all", "n_found"] / agg.loc["all", "n_truth"]),
           recall_rb=float(agg.loc["rb", "n_found"] / agg.loc["rb", "n_truth"]),
           precision_all=float(agg.loc["all", "n_cands_true"] / agg.loc["all", "n_cands"]),
           precision_rb=float(agg.loc["rb", "n_cands_true"] / agg.loc["rb", "n_cands"]),
           recall_by_kind={k: float(T[T.kind == k].found_all.mean()) for k in T.kind.unique()},
           recall_rb_by_kind={k: float(T[T.kind == k].found_rb.mean()) for k in T.kind.unique()},
           truth_counts=T.kind.value_counts().to_dict(),
           recall_variable_by_dmag=rec_dm,
           astrometry=dict(n=len(M), dra_sigma=robust_sigma(dra), ddec_sigma=robust_sigma(ddec),
                           median_sep=float(np.median(np.hypot(dra, ddec)))),
           photometry=dict(n=len(br), dflux_ratio_median=float(np.median(ratio)),
                           dflux_ratio_sigma=robust_sigma(ratio)),
           motion=dict(n_truth_moving_kept=int(len(mv)),
                       n_classified_moving=int((mv.motion == "moving").sum()),
                       n_moving_label_total=int((CAT.motion == "moving").sum()),
                       n_moving_label_correct=int(((CAT.motion == "moving") & CAT.truth_moving).sum())),
           categories=CAT.category.value_counts().to_dict(),
           lightcurves=dict(n_sources=int(LC.src.nunique()) if len(LC) else 0,
                            mag_diff_median=float(np.median(lcok.mag - lcok.sdss_mag)) if len(lcok) else None,
                            mag_diff_sigma=robust_sigma(lcok.mag - lcok.sdss_mag) if len(lcok) else None,
                            n_points=len(lcok)))
json.dump(out, open(f"{O}/summary.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "epochs"}, indent=1, default=float))
print("ALL DONE", flush=True)
