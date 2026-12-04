"""Sensitivity of the main findings to two analysis choices (full Kaggle run).

1. Usability threshold on original AUROC (main analysis: 0.60): 0.50, 0.55, 0.60, 0.65, 0.70.
   Uses the per-pair tables results_kaggle/analysis_*.csv.
2. Uncertain (-1) evaluation labels on the training split (main analysis: U-Ones for atelectasis and edema,
   U-Zeros otherwise): all U-Zeros, all U-Ones, and uncertain studies excluded. Recomputed from per-image scores.
   (The validation set has radiologist labels without uncertainty, so it is unaffected.)

Usage: python -I scripts/sensitivity_full.py <ChX root>
Outputs: results_kaggle/extra/sensitivity_threshold.csv, sensitivity_uncertain.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RES = ROOT / "results_kaggle"
OUT = RES / "extra"
OUT.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("P", ROOT / "kaggle" / "pipeline.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
SYN = ["synth_photographic", "synth_digital"]


def summarise(a, real, label, extra):
    rows = []
    for meth, g in a.groupby("method"):
        out = {**extra, "method": meth, "real": real, "pairs": len(g),
               "drop_real": g[f"drop_{real}"].mean()}
        for s in SYN:
            out[f"drop_{s}"] = g[f"drop_{s}"].mean()
            out[f"rho_drops_{s}"] = spearmanr(g[f"drop_{real}"], g[f"drop_{s}"])[0] if len(g) > 3 else np.nan
            out[f"p_rho_{s}"] = spearmanr(g[f"drop_{real}"], g[f"drop_{s}"])[1] if len(g) > 3 else np.nan
        rows.append(out)
    return rows


# ---- 1. threshold
SETS = {"valid_oneplus": ("analysis_valid_phone_oneplus.csv", "phone_oneplus"),
        "train_nokia": ("analysis_train_phone_nokia.csv", "phone_nokia"),
        "train_iphone": ("analysis_train_phone_nokia+phone_iphone.csv", "phone_iphone")}
rows = []
for name, (f, real) in SETS.items():
    a = pd.read_csv(RES / f)
    for t in (0.50, 0.55, 0.60, 0.65, 0.70):
        g = a[a["auc_original"] >= t]
        rows += summarise(g, real, name, {"set": name, "min_auc": t})
thr = pd.DataFrame(rows)
thr.to_csv(OUT / "sensitivity_threshold.csv", index=False)

# ---- 2. uncertain labels (training split)
lab = pd.read_csv(ROOT / "data" / "chexphoto_train_labels.csv").astype({"Path": str})
lab["key"] = lab["Path"].str.extract(r"(patient\d+/study\d+/view\d+_\w+)\.jpg")[0]
lab = lab.drop_duplicates("key").set_index("key")
raw = {p: pd.to_numeric(lab[p], errors="coerce").fillna(0) for p in P.PATHOLOGIES}
scores = pd.read_csv(RES / "scores_train.csv.gz")
POLICIES = {"main (U-Ones atelectasis/edema)": lambda p, v: np.where(v == -1, 1 if p in P.U_ONES else 0, v),
            "all U-Zeros": lambda p, v: np.where(v == -1, 0, v),
            "all U-Ones": lambda p, v: np.where(v == -1, 1, v),
            "uncertain excluded": lambda p, v: np.where(v == -1, np.nan, v)}
rows = []
for policy, f in POLICIES.items():
    pairs = {"phone_nokia": [], "phone_iphone": []}
    for (m, meth, p), g in scores.groupby(["model", "method", "pathology"]):
        w = g.pivot_table(index="key", columns="condition", values="score")
        yv = pd.Series(f(p, raw[p].values), index=raw[p].index).reindex(w.index)
        for real in pairs:
            ww = w.dropna(subset=["original", real] + SYN)
            y = yv.reindex(ww.index)
            keep = y.notna().values
            y, ww = y[keep].astype(int).values, ww[keep]
            if len(y) == 0 or y.min() == y.max():
                continue
            auc = {c: P._auc(y, ww[c].values) for c in ["original", real] + SYN}
            if auc["original"] < 0.60:
                continue
            pairs[real].append({"method": meth, f"drop_{real}": auc["original"] - auc[real],
                                **{f"drop_{s}": auc["original"] - auc[s] for s in SYN}})
    for real, pr in pairs.items():
        rows += summarise(pd.DataFrame(pr), real, real, {"policy": policy})
unc = pd.DataFrame(rows)
unc.to_csv(OUT / "sensitivity_uncertain.csv", index=False)

pd.set_option("display.width", 220)
print(thr[thr["method"] == "probe"].round(3).to_string(index=False))
print(unc.round(3).to_string(index=False))
