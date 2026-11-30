"""External baseline for per-epoch detection: our segmentation vs SEP
(the Python port of SExtractor).  Reports source counts and centroid
agreement for matched sources on one science image.
Usage: python scripts/compare_sep.py SCIIMG MSKIMG
"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import sep
from ztfdia.io import load_frame, load_ztf_mask
from ztfdia.preprocess import saturation_mask
from ztfdia.background import estimate_background
from ztfdia.detect import detect_sources
from ztfdia.register import match_points

s = load_frame(sys.argv[1]); m = load_ztf_mask(sys.argv[2])
sat = saturation_mask(s.data, s.saturate); bad = m | sat
bkg, rms = estimate_background(s.data, bad)
img = np.where(bad, 0, s.data - bkg).astype(np.float64)
fw = float(s.header["SEEING"]) / float(s.header["PIXSCALE"])
ours, _ = detect_sources(img.astype(np.float32), rms, bad, sat, thresh=3.0, fwhm=fw)
sb = sep.Background(np.ascontiguousarray(s.data, dtype=np.float64), mask=bad, bw=64, bh=64)
sg = fw / 2.3548
ax = np.arange(-3, 4)
gk = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sg * sg))
# same detection rule as ours: PSF-matched Gaussian filter, 3 sigma, 5 px (SEP's matched filtering)
theirs = sep.extract(np.ascontiguousarray(s.data, dtype=np.float64) - sb.back(), 3.0, err=rms.astype(np.float64),
                     mask=bad, minarea=5, filter_kernel=gk, filter_type="matched")
xo, yo = ours.xwin.values, ours.ywin.values
ia, ib = match_points(np.c_[xo, yo], np.c_[theirs["x"], theirs["y"]], radius=1.5)
bright = ours.snr.values[ia] > 30
d = np.hypot(xo[ia] - theirs["x"][ib], yo[ia] - theirs["y"][ib])
bkgdiff = float(np.median(np.abs(bkg - sb.back())[~bad]))
out = dict(n_ours=len(ours), n_sep=len(theirs), n_matched=len(ia),
           centroid_diff_median_px=float(np.median(d)), centroid_diff_bright_px=float(np.median(d[bright])),
           background_abs_diff_median_dn=bkgdiff, background_rms_dn=float(np.median(rms)))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "sep_comparison.json"), "w"), indent=1)
