"""Train and compare real-bogus classifiers.

Positives: recovered synthetic injections (known to be real point sources).
Negatives: candidates from the un-injected difference images that have no
ZTF alert counterpart with drb > 0.5 (overwhelmingly subtraction artefacts).
Evaluation is out-of-fold: by epoch when several epochs exist, otherwise
by a spatial split of the field (left/right halves), so no candidate is
scored by a model that saw its neighbourhood.

Usage: python scripts/train_realbogus.py --target m101
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ztfdia.realbogus import FEATURES, LogisticRegression, GradientBoostedTrees, auc, roc_curve

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="m101")
ap.add_argument("--res", default=os.path.join(os.path.dirname(__file__), "..", "results"))
ap.add_argument("--no-cnn", action="store_true")
ap.add_argument("--no-star-inj", action="store_true", help="ablation: random-sky injections only")
ap.add_argument("--tag", default="")
args = ap.parse_args()
R = os.path.join(args.res, args.target)

base, bcut, pos, pcut = [], [], [], []
for f in sorted(glob.glob(f"{R}/*_cands.csv")):
    if "prod" in f:
        continue
    c = pd.read_csv(f)
    base.append(c)
    bcut.append(np.load(f.replace("_cands.csv", "_cutouts.npy")))
for f in sorted(glob.glob(f"{R}/*_inj*_recovered.csv")):
    if args.no_star_inj and "injstar" in f:
        continue
    c = pd.read_csv(f)
    pos.append(c)
    pcut.append(np.load(f.replace("_recovered.csv", "_cutouts.npy")))
base, bcut = pd.concat(base, ignore_index=True), np.concatenate(bcut)
pos, pcut = pd.concat(pos, ignore_index=True), np.concatenate(pcut)
real_alert = base.alert_drb.fillna(-1).astype(float) > 0.5
neg_mask = ~real_alert.values
X = np.r_[pos[FEATURES].values, base[FEATURES].values[neg_mask]].astype(float)
y = np.r_[np.ones(len(pos)), np.zeros(neg_mask.sum())]
cut = np.concatenate([pcut, bcut[neg_mask]])
meta = pd.concat([pos[["epoch", "x"]], base.loc[neg_mask, ["epoch", "x"]]], ignore_index=True)
epochs = sorted(meta.epoch.unique())
fold = (np.isin(meta.epoch, epochs[1::2]).astype(int) if len(epochs) > 1
        else (meta.x.values >= 1600).astype(int))
fold_all = (np.isin(base.epoch, epochs[1::2]).astype(int) if len(epochs) > 1
            else (base.x.values >= 1600).astype(int))
print(f"training set: {int(y.sum())} real (injected), {int((1 - y).sum())} bogus; "
      f"split={'epoch' if len(epochs) > 1 else 'spatial'}", flush=True)


def prep_cut(cu):
    """Robustly normalised 3-channel stamps: D/sigma, science, reference."""
    out = cu.copy()
    out[:, 0] = np.clip(out[:, 0], -20, 20) / 5
    for ch in (1, 2):
        z = out[:, ch]
        med = np.median(z, axis=(1, 2), keepdims=True)
        mad = np.median(np.abs(z - med), axis=(1, 2), keepdims=True) * 1.4826 + 1e-3
        out[:, ch] = np.arcsinh((z - med) / mad / 3)
    return out.astype(np.float32)


def train_cnn(Xc, yc, epochs=40, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt, yt = torch.tensor(Xc), torch.tensor(yc, dtype=torch.float32)
    wpos = (1 - yc).sum() / max(yc.sum(), 1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(wpos, dtype=torch.float32))
    n = len(yt)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            b = perm[i:i + 128]
            xb = Xt[b]
            k = int(torch.randint(0, 4, (1,)))          # dihedral augmentation
            xb = torch.rot90(xb, k, (2, 3))
            if torch.rand(1) < 0.5:
                xb = torch.flip(xb, (3,))
            opt.zero_grad()
            loss = lossf(net(xb).squeeze(1), yt[b])
            loss.backward()
            opt.step()
    net.eval()
    return net


def cnn_predict(net, Xc):
    import torch
    with torch.no_grad():
        outs = [torch.sigmoid(net(torch.rot90(torch.tensor(Xc), k, (2, 3))).squeeze(1)) for k in range(4)]
    return torch.stack(outs).mean(0).numpy()


models = {"logistic": lambda: LogisticRegression(), "boosted_trees": lambda: GradientBoostedTrees()}
scores = {m: np.zeros(len(y)) for m in models}
scores_all = {m: np.zeros(len(base)) for m in models}
use_cnn = not args.no_cnn
if use_cnn:
    try:
        import torch  # noqa: F401
        scores["cnn"] = np.zeros(len(y))
        scores_all["cnn"] = np.zeros(len(base))
        cut_p, cut_all = prep_cut(cut), prep_cut(bcut)
    except ImportError:
        use_cnn = False
importance = []
for k in (0, 1):
    tr, te = fold != k, fold == k
    te_all = fold_all == k
    for m, mk in models.items():
        clf = mk().fit(X[tr], y[tr])
        scores[m][te] = clf.predict_proba(X[te])
        scores_all[m][te_all] = clf.predict_proba(base[FEATURES].values[te_all].astype(float))
        if m == "boosted_trees":
            importance.append(clf.importance)
    if use_cnn:
        net = train_cnn(cut_p[tr], y[tr])
        scores["cnn"][te] = cnn_predict(net, cut_p[te])
        scores_all["cnn"][te_all] = cnn_predict(net, cut_all[te_all])

summary = {}
rocs = {}
for m, s in scores.items():
    fp, tp = roc_curve(y, s)
    rocs[m] = np.c_[fp, tp]
    thr95 = np.quantile(s[y == 1], 0.05)            # keeps 95% of injected real sources
    thr90 = np.quantile(s[y == 1], 0.10)
    summary[m] = dict(auc=auc(y, s),
                      fpr_at_tpr95=float(np.mean(s[y == 0] >= thr95)),
                      fpr_at_tpr90=float(np.mean(s[y == 0] >= thr90)),
                      tpr_at_0p5=float(np.mean(s[y == 1] >= 0.5)),
                      fpr_at_0p5=float(np.mean(s[y == 0] >= 0.5)),
                      thr_tpr90=float(thr90))
    base["rb_" + m] = scores_all[m]
    print(f"{m:14s} AUC={summary[m]['auc']:.4f}  FPR@TPR95={summary[m]['fpr_at_tpr95']:.3f} "
          f"FPR@TPR90={summary[m]['fpr_at_tpr90']:.3f}", flush=True)
imp = pd.Series(np.mean(importance, 0), index=FEATURES).sort_values(ascending=False)
summary["gbt_feature_usage"] = imp.to_dict()
summary["n_pos"], summary["n_neg"] = int(y.sum()), int((1 - y).sum())
summary["split"] = "epoch" if len(epochs) > 1 else "spatial"
# how do the genuine ZTF alerts score?
ra = base[real_alert]
summary["real_alert_scores"] = ra[["alert_objectId", "epoch"] + [c for c in base.columns if c.startswith("rb_")]].to_dict("records")
json.dump(summary, open(f"{R}/realbogus_summary{args.tag}.json", "w"), indent=1, default=float)
np.savez(f"{R}/realbogus_roc{args.tag}.npz", **rocs)
base.to_csv(f"{R}/candidates_scored{args.tag}.csv", index=False)
print(imp.round(3).to_string())
print("real alerts:", summary["real_alert_scores"])
