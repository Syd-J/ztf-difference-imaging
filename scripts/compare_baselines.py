"""External registration baseline: astroalign (triangle matching).

astroalign recognises stars by the shapes of the triangles they form and fits
a similarity transform (rotation, scale, shift). Our ZTF reference image is
mirrored relative to the science image, which such a transform cannot
represent, so astroalign is expected to fail here; our own registration
searches all 8 flips and rotations of the square.

Usage: python scripts/compare_baselines.py data/m101
Writes results/baseline_astroalign.json.
"""
import json, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import astroalign as aa
from ztfdia.pipeline import Config, prepare_reference, prepare_science
from ztfdia.register import register_catalogs, match_points

D = sys.argv[1]
cfg = Config(cr_reject=False)
ref = prepare_reference(f"{D}/ztf_000792_zr_c07_q2_refimg.fits", f"{D}/ztf_000792_zr_c07_q2_refunc.fits", cfg)
base = f"{D}/ztf_20250618326181_000792_zr_c07_o_q2"
sci = prepare_science(base + "_sciimg.fits", base + "_mskimg.fits", cfg)

# bright, unsaturated stars, brightest first
rc = ref.meta["cat"]; rc = rc[(rc.snr > 20) & ~rc.flag_sat].sort_values("snr", ascending=False)
sc = sci.meta["cat"]; sc = sc[(sc.snr > 20) & ~sc.flag_sat].sort_values("snr", ascending=False)
# independent check pairs: stars matched through the archive's own sky coordinates (WCS)
u0, v0 = sci.wcs.world_to_pixel(ref.wcs.pixel_to_world(rc.xwin.values, rc.ywin.values))
ia, ib = match_points(np.c_[u0, v0], np.c_[sc.xwin, sc.ywin], radius=1.5)
src = np.c_[rc.xwin.values[ia], rc.ywin.values[ia]]
dst = np.c_[sc.xwin.values[ib], sc.ywin.values[ib]]

out = dict(n_check_stars=int(len(src)))
t = time.time()
T, info = register_catalogs(ref.meta["cat"], sci.meta["cat"], ref.data, sci.data, order=2)
u, v = T(src[:, 0], src[:, 1])
r = np.hypot(u - dst[:, 0], v - dst[:, 1])
out["ours"] = dict(status="ok", orientation=info["orientation"], median_error_px=float(np.median(r)),
                   seconds=round(time.time() - t, 1))
t = time.time()
try:
    tf, _ = aa.find_transform(np.c_[rc.xwin, rc.ywin][:300], np.c_[sc.xwin, sc.ywin][:300])
    p = tf(src)
    out["astroalign"] = dict(status="ok", median_error_px=float(np.median(np.hypot(p[:, 0] - dst[:, 0], p[:, 1] - dst[:, 1]))),
                             seconds=round(time.time() - t, 1))
except Exception as e:  # noqa: BLE001
    out["astroalign"] = dict(status="failed", error=f"{type(e).__name__}: {e}", seconds=round(time.time() - t, 1))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "baseline_astroalign.json"), "w"), indent=1)
