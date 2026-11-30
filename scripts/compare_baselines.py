"""External baselines named in the proposal: astroalign (registration) and photutils (detection)."""
import json, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import astroalign as aa
from photutils.detection import DAOStarFinder
from ztfdia.pipeline import Config, prepare_reference, prepare_science
from ztfdia.register import register_catalogs, match_points
D = sys.argv[1]
cfg = Config(cr_reject=False)
ref = prepare_reference(f"{D}/ztf_000792_zr_c07_q2_refimg.fits", f"{D}/ztf_000792_zr_c07_q2_refunc.fits", cfg)
base = f"{D}/ztf_20250618326181_000792_zr_c07_o_q2"
sci = prepare_science(base + "_sciimg.fits", base + "_mskimg.fits", cfg)
out = {}
# --- registration: ours vs astroalign, scored on the same independent star pairs (WCS-matched)
t = time.time(); T, info = register_catalogs(ref.meta["cat"], sci.meta["cat"], ref.data, sci.data, order=2); t_ours = time.time() - t
rc = ref.meta["cat"][(ref.meta["cat"].snr > 20) & ~ref.meta["cat"].flag_sat].sort_values("snr", ascending=False)
sc = sci.meta["cat"][(sci.meta["cat"].snr > 20) & ~sci.meta["cat"].flag_sat].sort_values("snr", ascending=False)
sky = ref.wcs.pixel_to_world(rc.xwin.values, rc.ywin.values)
u0, v0 = sci.wcs.world_to_pixel(sky)
ia, ib = match_points(np.c_[u0, v0], np.c_[sc.xwin, sc.ywin], radius=1.5)
src, dst = np.c_[rc.xwin.values[ia], rc.ywin.values[ia]], np.c_[sc.xwin.values[ib], sc.ywin.values[ib]]
u, v = T(src[:, 0], src[:, 1]); r_ours = np.hypot(u - dst[:, 0], v - dst[:, 1])
t = time.time()
try:
    tf, (s_list, t_list) = aa.find_transform(np.c_[rc.xwin, rc.ywin][:300], np.c_[sc.xwin, sc.ywin][:300])
    t_aa = time.time() - t
    p = tf(src); r_aa = np.hypot(p[:, 0] - dst[:, 0], p[:, 1] - dst[:, 1])
    out["registration"] = dict(n_check=len(src), ours_rms=float(np.sqrt(np.mean(r_ours ** 2))), ours_median=float(np.median(r_ours)),
                               astroalign_rms=float(np.sqrt(np.mean(r_aa ** 2))), astroalign_median=float(np.median(r_aa)),
                               astroalign_reflection=bool(np.linalg.det(tf.params[:2, :2]) < 0), t_ours=t_ours, t_astroalign=t_aa)
except Exception as e:
    # astroalign fits a similarity transform (no reflection): retry with the
    # science coordinates mirrored in x, i.e. with the flip supplied by hand
    W = sci.shape[1]
    flip = lambda q: np.c_[W - 1 - q[:, 0], q[:, 1]]
    t = time.time()
    tf, _ = aa.find_transform(np.c_[rc.xwin, rc.ywin][:300], flip(np.c_[sc.xwin, sc.ywin].values[:300]))
    t_aa = time.time() - t
    p = flip(tf(src)); r_aa = np.hypot(p[:, 0] - dst[:, 0], p[:, 1] - dst[:, 1])
    out["registration"] = dict(n_check=len(src), astroalign_error_unflipped=str(e),
                               ours_rms=float(np.sqrt(np.mean(r_ours ** 2))), ours_median=float(np.median(r_ours)),
                               astroalign_flipped_rms=float(np.sqrt(np.mean(r_aa ** 2))),
                               astroalign_flipped_median=float(np.median(r_aa)), t_ours=t_ours, t_astroalign=t_aa)
# --- detection: ours vs photutils DAOStarFinder at the same 5-sigma threshold
img = np.where(sci.mask, 0, sci.data).astype(float)
rms = float(np.median(sci.bkg_rms))
fw = float(sci.header["SEEING"]) / float(sci.header["PIXSCALE"])
t = time.time(); dao = DAOStarFinder(fwhm=fw, threshold=5 * rms)(img); t_dao = time.time() - t
ours = sci.meta["cat"]; ours5 = ours[ours.snr > 5]
ia, ib = match_points(np.c_[ours5.xwin, ours5.ywin], np.c_[dao["xcentroid"], dao["ycentroid"]], radius=1.5)
d = np.hypot(ours5.xwin.values[ia] - dao["xcentroid"][ib], ours5.ywin.values[ia] - dao["ycentroid"][ib])
out["detection"] = dict(n_ours=len(ours5), n_photutils=len(dao), n_matched=len(ia),
                        frac_photutils_matched=len(ia) / len(dao), centroid_median_px=float(np.median(d)), t_photutils=t_dao)
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "baselines_astroalign_photutils.json"), "w"), indent=1)
