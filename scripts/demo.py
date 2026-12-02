"""Live demo: one ZTF image of M101 through the whole pipeline (1-2 minutes).

Usage (from the repository root):
    python scripts/demo.py

The first run downloads the reference and one science image from IRSA
(about 150 MB). It then runs stages 1-6 on the 2025-06-18 image,
cross-matches the candidates with ZTF's own alerts for that image, and
saves a figure of supernova SN 2023ixf before and after PSF matching.

See notebooks/project_deliverables.ipynb for the full walkthrough of the deliverables.
"""
import argparse
import os
import sys
import time
import warnings

EPOCH = 20250618326181          # the science exposure used in the report


def step(n, text):
    print(f"\n[{n}] {text}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
                    help="path to the repository (default: this script's repository)")
    ap.add_argument("--data", default=None, help="data folder (default: <repo>/data)")
    ap.add_argument("--out", default="demo_output", help="where to save the figure")
    ap.add_argument("--no-download", action="store_true", help="fail instead of downloading missing files")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    if not os.path.isdir(os.path.join(repo, "ztfdia")):
        sys.exit(f"Can't find the ztfdia package in {repo}. Pass --repo <path to the cloned repository>.")
    sys.path.insert(0, repo)
    sys.path.insert(0, os.path.join(repo, "scripts"))
    warnings.filterwarnings("ignore")

    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ztfdia.io import fetch_epoch, fetch_reference, read_alerts
    from ztfdia.pipeline import Config, prepare_reference, run_epoch
    from ztfdia.evaluate import sky_match
    from targets import TARGETS

    t = TARGETS["m101"]
    data = os.path.join(os.path.abspath(args.data or os.path.join(repo, "data")), "m101")
    pre = f"ztf_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_q{t['qid']}"
    base = f"{data}/ztf_{EPOCH}_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_o_q{t['qid']}_"
    need = [f"{data}/{pre}_refimg.fits", f"{data}/{pre}_refunc.fits",
            base + "sciimg.fits", base + "mskimg.fits", base + "alerts_ztf.tar.gz"]
    t_start = time.time()

    # ------------------------------------------------------------------ data
    step(0, "Data")
    missing = [p for p in need if not os.path.exists(p)]
    if missing and args.no_download:
        sys.exit("Missing files (run without --no-download to fetch them):\n  " + "\n  ".join(missing))
    if missing:
        print("   downloading from IRSA (about 150 MB, first run only) ...", flush=True)
        fetch_reference(t["field"], t["filter"], t["ccd"], t["qid"], data)
        fetch_epoch(dict(filefracday=EPOCH, field=t["field"], filtercode=t["filter"],
                         ccdid=t["ccd"], qid=t["qid"]), data,
                    products=("sciimg.fits", "mskimg.fits", "alerts_ztf.tar.gz"))
        missing = [p for p in need if not os.path.exists(p)]
        if missing:
            sys.exit("IRSA did not deliver all files (it sometimes returns HTTP 500). "
                     "Wait a few minutes and run again.\n  " + "\n  ".join(missing))
    print(f"   ZTF field {t['field']}, CCD {t['ccd']}, quadrant {t['qid']}, r band; "
          f"science image {EPOCH} (2025-06-18) vs ZTF's reference (coadd of 18 images)")

    # ------------------------------------------------------------- reference
    step("1-3", "Reference: background, star detection, empirical PSF")
    t0 = time.time()
    cfg = Config()
    ref = prepare_reference(need[0], need[1], cfg)
    print(f"   {len(ref.meta['cat'])} sources detected; PSF built from {ref.meta['n_psf_stars']} stars; "
          f"PSF FWHM {ref.meta['fwhm']:.2f} px  ({time.time() - t0:.0f} s)")

    # --------------------------------------------------------------- science
    step("1-6", "Science image: preprocess -> background -> detect -> register -> PSF-match -> subtract -> detect changes")
    t0 = time.time()
    res = run_epoch(need[2], need[3], ref, cfg, verbose=False)
    info, reg = res.info, res.info["registration"]
    peaks = sorted(reg["pc_peaks"].items(), key=lambda kv: -kv[1])
    print(f"   stage 1: {info['n_cr']} cosmic-ray pixels flagged; stage 3: {info['n_sci_sources']} sources")
    print(f"   stage 4: orientation found = '{reg['orientation']}' (correlation peak {peaks[0][1]:.3f}; "
          f"next best '{peaks[1][0]}' {peaks[1][1]:.3f})")
    print(f"            {reg['n_match']} matched stars, alignment error {reg['rms']:.3f} px")
    print(f"   stage 5: PSF FWHM science {info['fwhm_sci']:.2f} px vs reference {info['fwhm_ref']:.2f} px "
          f"-> blurred the {info['convolved']} image")
    print(f"            kernel fitted on {info.get('n_stamps', '?')} star stamps; "
          f"kernel sum (flux ratio) {info.get('kernel_scale', float('nan')):.3f}")
    c = res.cands
    print(f"   stage 6: S/N map rescaled by {info['snr_empirical_scale']:.2f} (correlated noise); "
          f"{len(c)} candidates above 5 sigma ({int((c.sign > 0).sum())} brighter, "
          f"{int((c.sign < 0).sum())} dimmer)")
    print(f"   ({time.time() - t0:.0f} s)")

    # -------------------------------------------------------- cross-match
    step(8, "Check against ZTF's own alerts for this image")
    al = read_alerts(need[4])
    j, d = sky_match(al.ra.values, al.dec.values, c.ra.values, c.dec.values, 1.5)
    for k in range(len(al)):
        a = al.iloc[k]
        kind = "real" if a.drb > 0.5 else "bogus (per ZTF's classifier)"
        if j[k] >= 0:
            m = c.iloc[j[k]]
            ours = (f"FOUND {d[k]:.2f}\" away, S/N {m.snr:+.1f}, mag {m.mag:.2f}")
        else:
            ours = "not in our candidate list"
        print(f"   {a.objectId}: ZTF mag {a.magpsf:.2f}, {kind:28s} -> {ours}")

    # ---------------------------------------------------------------- figure
    name, ra0, dec0 = t["sn"]
    xs, ys = ref.wcs.world_to_pixel_values(ra0, dec0)
    h = 60
    y0, x0 = int(round(float(ys))), int(round(float(xs)))
    crop = lambda a: a[y0 - h:y0 + h, x0 - h:x0 + h]
    sd = np.sqrt(np.clip(res.var, 1e-6, None)) * info["snr_empirical_scale"]
    k = info.get("kernel_scale", 1.0)
    S, R = res.sci_res, ref.data
    naive = (S * k - R) if info["convolved"] == "science" else (S - R * k)
    panels = [(crop(S), "science (registered)", "img"), (crop(R), "reference", "img"),
              (crop(naive / sd), "subtracted WITHOUT\nPSF matching", "diff"),
              (crop(res.D / sd), "subtracted WITH\nPSF matching", "diff"),
              (crop(res.snr), "matched-filter S/N", "diff")]
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.8))
    for a, (img, title, kind) in zip(ax, panels):
        if kind == "img":
            lo, hi = np.nanpercentile(img, [5, 99.7])
            a.imshow(np.arcsinh(np.clip((img - lo) / (hi - lo), 0, None) * 10), cmap="gray_r", origin="lower")
        else:
            a.imshow(img, cmap="gray_r", vmin=-5, vmax=8, origin="lower")
        a.add_patch(plt.Circle((xs - x0 + h, ys - y0 + h), 8, fill=False, color="red", lw=1.5))
        a.set_title(title, fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{name} (red circle) in M101, ZTF 2025-06-18", fontsize=11)
    os.makedirs(args.out, exist_ok=True)
    out = os.path.abspath(os.path.join(args.out, "demo_sn2023ixf.png"))
    fig.savefig(out, dpi=130, bbox_inches="tight")

    js, ds = sky_match([ra0], [dec0], c.ra.values, c.dec.values, 1.5)
    if js[0] >= 0:
        m = c.iloc[js[0]]
        print(f"\n   {name}: detected at S/N {m.snr:.1f}, magnitude {m.mag:.2f}, "
              f"{ds[0]:.2f}\" from its catalogued position")
    print(f"\nFigure saved: {out}")
    print(f"Total time: {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
