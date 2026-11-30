"""Stripe 82 figure: reference / science / difference around an appeared source, and completeness."""
import json, os, sys, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ztfdia.pipeline import Config, prepare_reference, run_epoch
from ztfdia.inject import completeness_model
D = sys.argv[1]; R = os.path.join(os.path.dirname(__file__), "..", "results", "s82")
F = os.path.join(os.path.dirname(__file__), "..", "figures")
cfg = Config()
ref = prepare_reference(f"{D}/s82_2728_r_sciimg.fits", f"{D}/s82_2728_r_refunc.fits", cfg)
res = run_epoch(f"{D}/s82_4198_r_sciimg.fits", None, ref, cfg, verbose=False)
t = pd.read_csv(f"{R}/truth.csv"); t = t[(t.run == 4198) & (t.kind == "new") & t.found_all].sort_values("mag")
ra, dec = (t.ra.iloc[0], t.dec.iloc[0]) if len(t) else (320.81, -0.106)
x, y = ref.wcs.world_to_pixel_values(ra, dec); h = 60
cr = lambda a: a[int(y) - h:int(y) + h, int(x) - h:int(x) + h]
sd = np.sqrt(np.clip(res.var, 1e-6, None)) * res.info["snr_empirical_scale"]
fig, ax = plt.subplots(1, 4, figsize=(12, 3), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.5]))
for a, img, tt in zip(ax[:3], [cr(ref.data), cr(res.sci_res), cr(res.D / sd)], ["reference (run 2728)", "science (run 4198)", r"$D/\sigma$"]):
    if tt.startswith("$"):
        a.imshow(img, cmap="gray_r", vmin=-5, vmax=8, origin="lower")
    else:
        lo, hi = np.percentile(img, [5, 99.5]); a.imshow(np.arcsinh((img - lo) / (hi - lo) * 10), cmap="gray_r", origin="lower")
    a.add_patch(plt.Circle((h, h), 6, fill=False, color="r")); a.set_title(tt, fontsize=9); a.set_xticks([]); a.set_yticks([])
c = pd.read_csv(f"{R}/completeness.csv"); s = json.load(open(f"{R}/summary.json"))["completeness"]
ax[3].errorbar(c.mag, c.eff, c.err, fmt="o", ms=3, color="k", capsize=0)
mm = np.linspace(18, 23.5, 200); ax[3].plot(mm, completeness_model(mm, s["eps0"], s["m50"], s["w"]), "k-", lw=1)
ax[3].set_xlabel("injected r magnitude"); ax[3].set_ylabel("efficiency"); ax[3].set_title(f"Stripe 82: $m_{{50}}$ = {s['m50']:.2f}", fontsize=9)
fig.savefig(f"{F}/fig_s82.png", dpi=150, bbox_inches="tight")
print("ok", ra, dec, res.info["convolved"], res.info["fwhm_sci"], res.info["fwhm_ref"])
