"""Final transient-candidate catalogue: real-bogus cut + coarse categories.

Writes results/<target>/transient_candidates.csv with sky position,
epoch, PSF magnitude, S/N, real-bogus score and category, and checks the
categories against the information carried by matched ZTF alerts.
Usage: python scripts/make_catalog.py --data DATA --target m101
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ztfdia.pipeline import Config, prepare_reference
from ztfdia.categorize import categorize
from ztfdia.evaluate import precision_recall
from targets import TARGETS

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--target", default="m101")
ap.add_argument("--model", default="boosted_trees")
ap.add_argument("--threshold", type=float, default=0.5)
ap.add_argument("--res", default=os.path.join(os.path.dirname(__file__), "..", "results"))
args = ap.parse_args()
R = os.path.join(args.res, args.target)
t = TARGETS[args.target]
D = os.path.join(args.data, args.target)
pre = f"ztf_{t['field']:06d}_{t['filter']}_c{t['ccd']:02d}_q{t['qid']}"
ref = prepare_reference(f"{D}/{pre}_refimg.fits", f"{D}/{pre}_refunc.fits", Config())
summ = json.load(open(f"{R}/realbogus_summary.json"))
thr = args.threshold
c = pd.read_csv(f"{R}/candidates_scored.csv")
c["rb"] = c["rb_" + args.model]
c["real"] = c.rb >= thr
# same-night companions: exposures within 0.2 d of each other
jd = c.groupby("epoch").jd.first().sort_values()
cat_rows = []
stats = {}
for ep, g in c.groupby("epoch"):
    others = [e for e, j in jd.items() if e != ep and abs(j - jd[ep]) < 0.2]
    comp = c[(c.epoch.isin(others)) & c.real] if others else None
    gr = g[g.real]
    if len(gr):
        rc = ref.meta["cat"]
        fw_cat = float(rc[(rc.snr > 50) & ~rc.flag_sat].fwhm.median())   # same estimator as the catalogue
        cats = categorize(gr, gr, ref.data, ref.bkg_rms, rc, fw_cat, companion=comp)
        cat_rows.append(pd.concat([gr, cats], axis=1))
    al = pd.read_csv(f"{R}/{ep}_alerts.csv")
    stats[int(ep)] = dict(before_rb=precision_recall(g, al), after_rb=precision_recall(gr, al))
cat = pd.concat(cat_rows, ignore_index=True) if cat_rows else pd.DataFrame()
cols = ["epoch", "jd", "ra", "dec", "x", "y", "mag", "mag_err", "snr", "sign", "rb", "change",
        "context", "motion", "category", "alert_objectId", "alert_drb", "alert_magpsf",
        "alert_ssdistnr", "alert_sgscore1"]
cat = cat[[k for k in cols if k in cat.columns]]
cat.to_csv(f"{R}/transient_candidates.csv", index=False, float_format="%.6f")
json.dump(dict(threshold=thr, model=args.model, per_epoch=stats,
               category_counts=cat.category.value_counts().to_dict() if len(cat) else {}),
          open(f"{R}/catalog_summary.json", "w"), indent=1, default=float)
print("threshold", thr, "kept", int(c.real.sum()), "of", len(c))
print(cat.category.value_counts() if len(cat) else "empty")
print(json.dumps(stats, indent=1, default=float))
if len(cat):
    print(cat[cat.alert_objectId.notna()][["alert_objectId", "mag", "alert_magpsf", "category", "rb"]])
