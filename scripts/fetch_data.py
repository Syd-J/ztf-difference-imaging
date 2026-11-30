"""Download the ZTF products used in this study from IRSA.

Usage:  python scripts/fetch_data.py --out data/
Targets are listed in scripts/targets.py (field / CCD / quadrant / filter and
the science exposures, identified by their 'filefracday').
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ztfdia.io import fetch_epoch, fetch_reference
from targets import TARGETS

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data")
ap.add_argument("--target", default=None)
args = ap.parse_args()
for name, t in TARGETS.items():
    if args.target and name != args.target:
        continue
    d = os.path.join(args.out, name)
    print(f"[{name}] reference")
    fetch_reference(t["field"], t["filter"], t["ccd"], t["qid"], d)
    for ffd in t["epochs"]:
        print(f"[{name}] {ffd}")
        fetch_epoch(dict(filefracday=ffd, field=t["field"], filtercode=t["filter"],
                         ccdid=t["ccd"], qid=t["qid"]), d)
