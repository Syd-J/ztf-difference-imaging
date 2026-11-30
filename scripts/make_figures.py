"""Figures for the report (written to figures/).

Usage: python scripts/make_figures.py --data DATA --target m101 [--heavy]
--heavy additionally re-runs registration (affine vs quadratic residual map)
and the two kernel-normalisation variants for the galaxy-residual profile.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from targets import TARGETS

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--target", default="m101")
ap.add_argument("--epoch", type=int, default=20250618326181)
ap.add_argument("--heavy", action="store_true")
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results", args.target)
E = os.path.join(ROOT, "results", "experiments")
F = os.path.join(ROOT, "figures")
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 150,
                     "savefig.bbox": "tight", "image.origin": "lower"})
ep = args.epoch


def zs(a, lo=1, hi=99.5):
    v = a[np.isfinite(a)]
    return np.percentile(v, lo), np.percentile(v, hi)


# 1 ------------------------------------------------------------ pipeline montage
f = f"{R}/{ep}_sncrop.npz"
if os.path.exists(f):
    z = np.load(f)
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.8))
    for a, k, t in zip(ax, ["S", "R", "D", "snr"],
                       ["science (registered)", "reference", r"difference $D/\sigma$",
                        "matched-filter S/N"]):
        img = z[k]
        if k in ("S", "R"):
            lo, hi = zs(img, 5, 99.7)
            a.imshow(np.arcsinh((img - lo) / (hi - lo) * 10), cmap="gray_r")
        else:
            a.imshow(img, cmap="gray_r", vmin=-5, vmax=8)
        a.set_title(t)
        a.set_xticks([]); a.set_yticks([])
        a.add_patch(plt.Circle((z["x0"], z["y0"]), 9, fill=False, color="r", lw=1))
    fig.savefig(f"{F}/fig_pipeline_sn.png")
    plt.close(fig)

# 2 ------------------------------------------------------------- experiment table/plots
f = f"{E}/{ep}_summary.csv"
if os.path.exists(f):
    ex = pd.read_csv(f).set_index("name")
    order = [n for n in ["method_naive", "interp_nearest", "interp_bilinear", "interp_bicubic",
                         "baseline", "reg_affine", "basis_gauss1", "basis_delta",
                         "kernel_spatially_constant", "norm_free_fit", "bkg_mesh64",
                         "direction_flipped", "method_zogy"] if n in ex.index]
    ex = ex.loc[order]
    lab = {"baseline": "baseline (Lanczos-3, AL)", "method_naive": "naive (no PSF match)",
           "interp_nearest": "nearest", "interp_bilinear": "bilinear", "interp_bicubic": "bicubic",
           "reg_affine": "affine registration", "basis_gauss1": "1 Gaussian basis",
           "basis_delta": "delta basis", "kernel_spatially_constant": "constant kernel",
           "norm_free_fit": "free kernel sum", "bkg_mesh64": "64px bkg mesh",
           "direction_flipped": "wrong direction", "method_zogy": "ZOGY"}
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    yy = np.arange(len(ex))
    cols = ["tab:red" if n == "baseline" else "tab:gray" for n in ex.index]
    ax[0].barh(yy, ex.star_resid_rms, color=cols); ax[0].set_xlim(0, ex.star_resid_rms.max() * 1.08)
    ax[0].set_xlabel(r"residual RMS at bright stars [$\sigma$]")
    ax[1].barh(yy, ex.n_cands, color=cols); ax[1].set_xscale("log")
    ax[1].set_xlabel(r"5$\sigma$ candidates (pre real-bogus)")
    ax[2].barh(yy, ex.m50, color=cols); ax[2].set_xlim(ex.m50.min() - 0.3, ex.m50.max() + 0.2)
    ax[2].set_xlabel(r"$m_{50}$ (50% efficiency) [mag]")
    ax[0].set_yticks(yy); ax[0].set_yticklabels([lab.get(n, n) for n in ex.index])
    ax[0].invert_yaxis()
    fig.savefig(f"{F}/fig_experiments.png")
    plt.close(fig)
    # crops for selected configurations
    sel = [n for n in ["method_naive", "interp_nearest", "basis_gauss1", "direction_flipped",
                       "baseline", "method_zogy"] if os.path.exists(f"{E}/{ep}_{n}_crops.npz")]
    if sel:
        fig, ax = plt.subplots(2, len(sel), figsize=(1.75 * len(sel), 3.6))
        ax = np.atleast_2d(ax)
        for i, n in enumerate(sel):
            z = np.load(f"{E}/{ep}_{n}_crops.npz")
            for j, k in enumerate(["field", "sn"]):
                ax[j, i].imshow(z[k], cmap="gray_r", vmin=-5, vmax=5)
                ax[j, i].set_xticks([]); ax[j, i].set_yticks([])
            ax[0, i].set_title(lab.get(n, n), fontsize=7)
        ax[0, 0].set_ylabel("star field"); ax[1, 0].set_ylabel("SN 2023ixf")
        fig.savefig(f"{F}/fig_config_crops.png")
        plt.close(fig)

# 3 ------------------------------------------------------------- completeness
inj = [pd.read_csv(f) for f in glob.glob(f"{R}/*_injections.csv")]
if inj:
    from ztfdia.inject import fit_completeness, completeness_model
    inj = pd.concat(inj, ignore_index=True)
    u = inj[~inj.on_mask]
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
    out = {}
    for name, s, col in [("all (unmasked)", np.ones(len(u), bool), "k"),
                         ("blank sky", u.ref_sb.values < 3, "tab:blue"),
                         ("on galaxy / star light", u.ref_sb.values >= 3, "tab:orange")]:
        if s.sum() < 30:
            continue
        tab, p = fit_completeness(u.mag_in.values[s], u.found.values[s])
        out[name] = dict(eps0=p[0], m50=p[1], w=p[2], n=int(s.sum()))
        if name.startswith("all"):
            ax[0].errorbar(tab.mag, tab.eff, tab.err, fmt="o", ms=3, color=col, capsize=0,
                           label=f"{name}: $m_{{50}}$={p[1]:.2f}")
        else:
            ax[0].plot([], [], color=col, label=f"{name} (n={int(s.sum())}): $m_{{50}}$={p[1]:.2f}")
        mm = np.linspace(17, 23, 200)
        ax[0].plot(mm, completeness_model(mm, *p), color=col, lw=1)
    ax[0].set_xlabel("injected magnitude (r)"); ax[0].set_ylabel("detection efficiency")
    ax[0].legend(fontsize=7); ax[0].set_ylim(-0.03, 1.05)
    rec = u[u.found]
    ax[1].scatter(rec.mag_in, rec.mag_out - rec.mag_in, s=3, alpha=0.5)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("injected magnitude"); ax[1].set_ylabel(r"$m_{\rm meas}-m_{\rm inj}$")
    ax[1].set_ylim(-1, 1)
    fig.savefig(f"{F}/fig_completeness.png")
    plt.close(fig)
    json.dump(dict(completeness=out, n_inj=len(inj), n_unmasked=len(u),
                   masked_frac=float(inj.on_mask.mean()),
                   astrometry_sep_median=float(rec.sep.median()),
                   astrometry_sep_p90=float(rec.sep.quantile(0.9)),
                   phot_bias_bright=float((rec.mag_out - rec.mag_in)[rec.mag_in < 19.5].median()),
                   phot_scatter_bright=float(1.4826 * (rec.mag_out - rec.mag_in)[rec.mag_in < 19.5].sub(
                       (rec.mag_out - rec.mag_in)[rec.mag_in < 19.5].median()).abs().median())),
              open(f"{R}/completeness_summary.json", "w"), indent=1, default=float)

# 4 ------------------------------------------------------------- real-bogus
f = f"{R}/realbogus_roc.npz"
if os.path.exists(f):
    roc = np.load(f)
    sm = json.load(open(f"{R}/realbogus_summary.json"))
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
    for m in roc.files:
        ax[0].plot(roc[m][:, 0], roc[m][:, 1], label=f"{m} (AUC {sm[m]['auc']:.3f})")
    ax[0].set_xscale("log"); ax[0].set_xlim(1e-3, 1)
    ax[0].set_xlabel("false-positive rate (bogus kept)"); ax[0].set_ylabel("true-positive rate")
    ax[0].legend(fontsize=7, loc="lower right")
    imp = pd.Series(sm["gbt_feature_usage"]).sort_values()
    ax[1].barh(imp.index, imp.values); ax[1].set_xlabel("split usage (boosted trees)")
    fig.savefig(f"{F}/fig_realbogus.png")
    plt.close(fig)

# 5 ------------------------------------------------------------- candidate gallery
f = f"{R}/candidates_scored.csv"
if os.path.exists(f):
    c = pd.read_csv(f)
    ep_c = c[c.epoch == ep].reset_index(drop=True)
    cu = np.load(f"{R}/{ep}_cutouts.npy")
    picks = []
    al = ep_c[ep_c.alert_drb.fillna(-1) > 0.5]
    for i in al.index[:2]:
        picks.append((i, f"alert {ep_c.alert_objectId[i]}"))
    bog = ep_c[(ep_c.alert_drb.fillna(-1) <= 0.5)].sort_values("rb_boosted_trees")
    for i in bog.index[:3]:
        picks.append((i, f"bogus (rb={ep_c.rb_boosted_trees[i]:.2f})"))
    fig, ax = plt.subplots(3, len(picks), figsize=(1.6 * len(picks), 5))
    for k, (i, t) in enumerate(picks):
        for j, nm in enumerate(["D/σ", "science", "reference"]):
            img = cu[i, j]
            if j == 0:
                ax[j, k].imshow(img, cmap="gray_r", vmin=-6, vmax=6)
            else:
                lo, hi = zs(img, 5, 99.5)
                ax[j, k].imshow(img, cmap="gray_r", vmin=lo, vmax=hi)
            ax[j, k].set_xticks([]); ax[j, k].set_yticks([])
            if k == 0:
                ax[j, k].set_ylabel(nm)
        ax[0, k].set_title(t, fontsize=6.5)
    fig.savefig(f"{F}/fig_gallery.png")
    plt.close(fig)

# 6 ------------------------------------------------------------- noise model
f = f"{R}/{ep}_snrhist.npz"
if os.path.exists(f):
    z = np.load(f)
    x = 0.5 * (z["edges"][1:] + z["edges"][:-1])
    h = z["hist"] / z["hist"].sum() / np.diff(z["edges"])
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.semilogy(x, h, drawstyle="steps-mid", label="normalised S/N map")
    ax.semilogy(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), "k--", lw=0.8, label=r"$\mathcal{N}(0,1)$")
    ax.set_ylim(1e-8, 1); ax.set_xlabel(r"S/N [$\sigma$]"); ax.legend(fontsize=7)
    fig.savefig(f"{F}/fig_noise.png")
    plt.close(fig)

# 7 ------------------------------------------------------------- kernels
f = f"{R}/{ep}_kernel.npz"
if os.path.exists(f):
    z = np.load(f)
    ks = z["kernels"]
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.2), gridspec_kw=dict(width_ratios=[1, 1.1]))
    big = np.block([[ks[j, i] for i in range(3)] for j in range(3)])
    ax[0].imshow(big, cmap="viridis"); ax[0].set_title("kernel at 3×3 field positions")
    ax[0].set_xticks([]); ax[0].set_yticks([])
    st = z["stamps"]
    ax[1].scatter(st[:, 0], st[:, 1], s=4, c="tab:blue")
    ax[1].set_aspect("equal"); ax[1].set_title(f"{len(st)} kernel-fit stamps (after clipping)")
    ax[1].set_xlim(0, 3200); ax[1].set_ylim(0, 3200)
    fig.savefig(f"{F}/fig_kernel.png")
    plt.close(fig)

# 8 ------------------------------------------------------------- light curve (multi-epoch)
summ = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/[0-9]*_summary.json"))]
if len(summ) >= 3:
    lc = pd.DataFrame([dict(jd=s["header"]["OBSJD"], mag=s["forced"].get("mag"),
                            flux=s["forced"].get("flux"), err=s["forced"].get("flux_err"),
                            zp=s["forced"].get("zp")) for s in summ])
    lc["merr"] = 1.0857 * lc.err / lc.flux.clip(lower=1e-9)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.errorbar(lc.jd - 2460000, lc.mag, lc.merr, fmt="o", ms=3, label="this work (forced PSF)")
    ax.invert_yaxis(); ax.set_xlabel("JD - 2460000"); ax.set_ylabel("r [mag]"); ax.legend(fontsize=7)
    fig.savefig(f"{F}/fig_lightcurve.png")
    plt.close(fig)

# 9 ------------------------------------------------------------- heavy: registration + galaxy residual
if args.heavy:
    from ztfdia.pipeline import Config, prepare_reference, prepare_science, run_epoch
    from ztfdia.register import register_catalogs
    t = TARGETS[args.target]
    D = os.path.join(args.data, args.target)
    pre = f"ztf_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_q{t['qid']}"
    base = f"{D}/ztf_{ep}_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_o_q{t['qid']}"
    prof = {}
    for norm in ["fit", "aperture"]:
        cfg = Config(norm=norm)
        ref = prepare_reference(f"{D}/{pre}_refimg.fits", f"{D}/{pre}_refunc.fits", cfg)
        res = run_epoch(base + "_sciimg.fits", base + "_mskimg.fits", ref, cfg, verbose=False)
        if norm == "fit":
            rc, sc = ref.meta["cat"], res.sci.meta["cat"]
            regs = {}
            for o in (1, 2):
                T, info = register_catalogs(rc, sc, ref.data, res.sci.data, order=o)
                a, b = rc.loc[info["ia"]], sc.loc[info["ib"]]
                u, v = T(a.xwin.values, a.ywin.values)
                regs[o] = (a.xwin.values, a.ywin.values, u - b.xwin.values, v - b.ywin.values, info["rms"])
        cx, cy = ref.wcs.world_to_pixel_values(210.80227, 54.34895)
        yy, xx = np.mgrid[0:ref.shape[0], 0:ref.shape[1]]
        rr = np.hypot(xx - cx, yy - cy)
        rb = np.arange(0, 800, 25)
        prof[norm] = [float(np.mean(res.D[(rr >= a) & (rr < a + 25) & ~res.mask]) /
                            np.mean(ref.data[(rr >= a) & (rr < a + 25) & ~res.mask])) for a in rb]
        prof[norm + "_info"] = dict(kernel_scale=res.info["kernel_scale"], n_cands=len(res.cands),
                                    aperture_ratio=res.info.get("aperture_ratio"))
        if norm == "fit":
            sd = np.sqrt(np.clip(res.var, 1e-6, None)) * res.info["snr_empirical_scale"]
            gal_fit = (res.D / sd)[int(cy) - 250:int(cy) + 250, int(cx) - 250:int(cx) + 250]
        else:
            sd = np.sqrt(np.clip(res.var, 1e-6, None)) * res.info["snr_empirical_scale"]
            gal_ap = (res.D / sd)[int(cy) - 250:int(cy) + 250, int(cx) - 250:int(cx) + 250]
            refcrop = ref.data[int(cy) - 250:int(cy) + 250, int(cx) - 250:int(cx) + 250]
        del res
    prof["radius"] = rb.tolist()
    json.dump(prof, open(f"{R}/galaxy_profile.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 4, figsize=(12, 3))
    lo, hi = zs(refcrop, 5, 99.5)
    ax[0].imshow(np.arcsinh((refcrop - lo) / (hi - lo) * 10), cmap="gray_r"); ax[0].set_title("reference (M101 core)")
    ax[1].imshow(gal_fit, cmap="gray_r", vmin=-5, vmax=5); ax[1].set_title("kernel sum fitted on stamps")
    ax[2].imshow(gal_ap, cmap="gray_r", vmin=-5, vmax=5); ax[2].set_title("kernel sum = aperture ratio")
    for a in ax[:3]:
        a.set_xticks([]); a.set_yticks([])
    ax[3].plot(rb + 12.5, 100 * np.array(prof["fit"]), "o-", ms=3, label="fitted sum")
    ax[3].plot(rb + 12.5, 100 * np.array(prof["aperture"]), "s-", ms=3, label="aperture-ratio sum")
    ax[3].axhline(0, color="k", lw=0.7); ax[3].set_xlabel("radius from M101 nucleus [px]")
    ax[3].set_ylabel(r"$\langle D\rangle / \langle R\rangle$ [%]"); ax[3].legend(fontsize=7)
    fig.savefig(f"{F}/fig_galaxy_residual.png")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    for a, o in zip(ax, (1, 2)):
        x, y, dx, dy, rms = regs[o]
        a.quiver(x, y, dx, dy, angles="xy", scale_units="xy", scale=1 / 600, width=0.003)
        a.set_aspect("equal"); a.set_xlim(0, 3200); a.set_ylim(0, 3200)
        a.set_title(f"{'affine' if o == 1 else 'quadratic'}: RMS {rms:.3f} px (arrows ×600)")
    fig.savefig(f"{F}/fig_registration.png")
    plt.close(fig)
print("figures:", sorted(os.listdir(F)))
