"""Does training the linear probe on synthetic (or real phone) images close the real-photo gap?

Uses the frozen embeddings saved by the Kaggle run (results_kaggle/emb/eval_train, eval_valid); no GPU needed.
Probes are trained on the CheXphoto training split, one version at a time, on the same radiographs:
  original | synth_photographic | synth_digital | synth_both (original + both synthetic) | phone_nokia
Patients are split 80/20; probes see only the 80%. Evaluation:
  valid   : 234 radiographs, radiologist labels, OnePlus photos (a phone never seen in training)
  heldout : held-out 20% of training patients, labeler labels, Nokia photos (+ iPhone where available)
Pairs (model x pathology) enter the summary when the clean-trained probe reaches AUROC >= 0.60 on the original
images of that evaluation set, so every training source is compared on the same pairs.

Usage: python -I scripts/probe_training_source.py <ChX root>
Outputs: results_kaggle/extra/probe_source_pairs.csv, probe_source_summary.csv, probe_source_contrasts.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RES = ROOT / "results_kaggle"
OUT = RES / "extra"
OUT.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("P", ROOT / "kaggle" / "pipeline.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

SEED = P.SEED
SOURCES = {"original": ["original"], "synth_photographic": ["synth_photographic"],
           "synth_digital": ["synth_digital"], "synth_both": ["original", "synth_photographic", "synth_digital"],
           "phone_nokia": ["phone_nokia"]}
N_BOOT = 1000


class _LocalLabels:  # stands in for the Redivis reader in P.photo_labels
    def __init__(self, csv):
        self.csv = csv

    def labels_csv(self, _):
        return pd.read_csv(self.csv)


def labels(csv):
    return P.photo_labels(_LocalLabels(csv), None)


def frame(tag):
    meta, emb = P.load_embeddings(RES / "emb", tag)
    meta["patient"] = meta["key"].str.split("/").str[0]
    return meta, emb


tr_meta, tr_emb = frame("eval_train")
va_meta, va_emb = frame("eval_valid")
y_tr_all = labels(ROOT / "data" / "chexphoto_train_labels.csv")
y_va_all = labels(ROOT / "data" / "valid_csv.csv")

rng = np.random.default_rng(SEED)
patients = np.array(sorted(tr_meta["patient"].unique()))
held = set(rng.choice(patients, size=int(round(0.2 * len(patients))), replace=False))
tr_meta["held"] = tr_meta["patient"].isin(held)
print(f"train patients {len(patients) - len(held)}, held-out patients {len(held)}", flush=True)


def fit_one(model, path, source):
    from sklearn.linear_model import LogisticRegressionCV
    m = (~tr_meta["held"]) & tr_meta["condition"].isin(SOURCES[source])
    X = tr_emb[model][m.values]
    y = y_tr_all.loc[tr_meta.loc[m, "key"], path].values
    clf = LogisticRegressionCV(Cs=np.logspace(-3, 2, 8), cv=5, scoring="roc_auc", max_iter=3000,
                               class_weight="balanced").fit(X, y)
    out = []
    for split, meta, emb, ylab, mask in (("valid", va_meta, va_emb, y_va_all, np.ones(len(va_meta), bool)),
                                          ("heldout", tr_meta, tr_emb, y_tr_all, tr_meta["held"].values)):
        mm = meta[mask]
        s = clf.decision_function(emb[model][mask])
        out.append(pd.DataFrame({"model": model, "pathology": path, "source": source, "split": split,
                                 "key": mm["key"].values, "patient": mm["patient"].values,
                                 "condition": mm["condition"].values, "score": s,
                                 "y": ylab.loc[mm["key"], path].values}))
    print(f"  {model:12s} {path:16s} {source}", flush=True)
    return pd.concat(out)


jobs = [(m, p, s) for m in tr_emb for p in P.PATHOLOGIES for s in SOURCES]
scores = pd.concat(Parallel(n_jobs=8, backend="threading")(delayed(fit_one)(*j) for j in jobs), ignore_index=True)
scores.to_csv(OUT / "probe_source_scores.csv.gz", index=False)  # per-image: stays local (gitignored)

REAL = {"valid": ["phone_oneplus"], "heldout": ["phone_nokia", "phone_iphone"]}
SYN = ["synth_photographic", "synth_digital"]


def pair_table(g, split):
    """AUROC per version over keys that have every version needed."""
    w = g.pivot_table(index=["key", "patient", "y"], columns="condition", values="score").reset_index()
    rows = {}
    for real in REAL[split]:
        cols = ["original", real] + SYN
        ww = w.dropna(subset=[c for c in cols if c in w])
        if real not in ww or ww["y"].nunique() < 2:
            continue
        rows[real] = ww
    return rows


pairs, boot_inputs = [], {}
for (model, path, source, split), g in scores.groupby(["model", "pathology", "source", "split"]):
    for real, ww in pair_table(g, split).items():
        y = ww["y"].values
        auc = {c: P._auc(y, ww[c].values) for c in ["original", real] + SYN}
        pairs.append({"model": model, "pathology": path, "source": source, "split": split, "real": real,
                      "n": len(ww), "pos": int(y.sum()), **{f"auc_{k}": v for k, v in auc.items()}})
        boot_inputs[(model, path, source, split, real)] = ww
pairs = pd.DataFrame(pairs)
pairs["auc_phone"] = [r[f"auc_{r['real']}"] for _, r in pairs.iterrows()]
pairs["drop_real"] = pairs["auc_original"] - pairs["auc_phone"]
for s in SYN:
    pairs[f"drop_{s}"] = pairs["auc_original"] - pairs[f"auc_{s}"]
# common usable pairs: clean-trained probe reaches 0.60 on originals
ref = pairs[pairs["source"] == "original"].set_index(["model", "pathology", "split", "real"])["auc_original"]
pairs["usable"] = [ref.get((r.model, r.pathology, r.split, r.real), 0) >= 0.60 for r in pairs.itertuples()]
pairs.to_csv(OUT / "probe_source_pairs.csv", index=False)

u = pairs[pairs["usable"]]
summary = u.groupby(["split", "real", "source"]).agg(
    pairs=("model", "size"), auc_original=("auc_original", "mean"), auc_phone=("auc_phone", "mean"),
    drop_real=("drop_real", "mean"), drop_synth_photographic=("drop_synth_photographic", "mean"),
    drop_synth_digital=("drop_synth_digital", "mean")).reset_index()
summary["gap_vs_photographic"] = summary["drop_real"] - summary["drop_synth_photographic"]
summary.to_csv(OUT / "probe_source_summary.csv", index=False)

# patient bootstrap of the difference from the clean-trained probe (mean over common usable pairs)
rng = np.random.default_rng(SEED)
rows = []
for (split, real), uu in u.groupby(["split", "real"]):
    keys = list(uu[["model", "pathology"]].drop_duplicates().itertuples(index=False))
    srcs = list(SOURCES)
    # same evaluation images for every source -> same row order; check, then share bootstrap indices
    data = {}
    for k in keys:
        base = boot_inputs[(k.model, k.pathology, "original", split, real)]
        for s in srcs:
            ww = boot_inputs[(k.model, k.pathology, s, split, real)]
            assert (ww["key"].values == base["key"].values).all()
        data[k] = (base["y"].values, base["patient"].values,
                   {s: (boot_inputs[(k.model, k.pathology, s, split, real)]["original"].values,
                        boot_inputs[(k.model, k.pathology, s, split, real)][real].values) for s in srcs})
    pats = np.array(sorted(set(np.concatenate([d[1] for d in data.values()]))))

    def stats(idx_of):
        """mean over pairs of (phone AUROC, real drop) for each source"""
        out = {s: [[], []] for s in srcs}
        for k, (y, pat, sc) in data.items():
            idx = idx_of(k)
            yy = y[idx]
            if yy.min() == yy.max():
                continue
            for s in srcs:
                o, ph = sc[s]
                a_ph = P._auc(yy, ph[idx])
                out[s][0].append(a_ph)
                out[s][1].append(P._auc(yy, o[idx]) - a_ph)
        return {s: (np.mean(v[0]), np.mean(v[1])) for s, v in out.items()}

    full = stats(lambda k: np.arange(len(data[k][0])))
    groups = {k: {p: np.where(d[1] == p)[0] for p in pats} for k, d in data.items()}
    boots = {s: np.zeros((N_BOOT, 2)) for s in srcs}
    for i in range(N_BOOT):
        draw = rng.choice(pats, len(pats))
        st = stats(lambda k: np.concatenate([groups[k][p] for p in draw]))
        for s in srcs:
            boots[s][i] = np.array(st[s]) - np.array(st["original"])
    for s in srcs[1:]:
        for j, metric in enumerate(("auc_phone", "drop_real")):
            lo, hi = np.percentile(boots[s][:, j], [2.5, 97.5])
            rows.append({"split": split, "real": real, "source": s, "metric": f"diff_{metric}_vs_clean",
                         "pairs": len(keys), "estimate": full[s][j] - full["original"][j], "ci_lo": lo, "ci_hi": hi})
    print(f"bootstrap done: {split} {real}", flush=True)
pd.DataFrame(rows).to_csv(OUT / "probe_source_contrasts.csv", index=False)

pd.set_option("display.width", 200)
print(summary.round(3).to_string(index=False))
print(pd.DataFrame(rows).round(3).to_string(index=False))
