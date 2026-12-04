"""Follow-up analysis of the full Kaggle run (results_kaggle/).

1. Per-model table (accuracy, real vs synthetic drop, label-free consistency).
2. Multiple-comparison correction (Holm and Benjamini-Hochberg) of summary_correlations.csv, per test family.
3. RQ3: where the synthetic proxy misleads - by pathology, model, model family, domain, and view.
4. RQ4: synthetic-to-real calibration, leave-one-model-out, plus cross-phone transfer (OnePlus valid -> Nokia/iPhone train).

Inputs are read-only. Outputs go to results_kaggle/analysis_full/.
Usage: python -I scripts/analysis_full.py <ChX root>
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RES = ROOT / "results_kaggle"
OUT = RES / "analysis_full"
OUT.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("P", ROOT / "kaggle" / "pipeline.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

FAMILY = {"biomedclip": "vision-language", "xrayclip": "vision-language", "pubmedclip": "vision-language",
          "openai_clip": "vision-language", "xraysiglip": "vision-language",
          "rad_dino": "self-supervised", "dinov2": "self-supervised"}
DOMAIN = {"biomedclip": "medical", "xrayclip": "medical", "pubmedclip": "medical", "xraysiglip": "medical",
          "rad_dino": "medical", "openai_clip": "general", "dinov2": "general"}
SYN = ("synth_photographic", "synth_digital")
SETS = {"valid_oneplus": ("valid_phone_oneplus", "phone_oneplus"),
        "train_nokia": ("train_phone_nokia", "phone_nokia"),
        "train_iphone": ("train_phone_nokia+phone_iphone", "phone_iphone")}
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def table(df, name, digits=3):
    df.to_csv(OUT / f"{name}.csv", index=False)
    say(f"\n### {name}\n")
    say(df.round(digits).to_markdown(index=False))


def load(set_name):
    f, real = SETS[set_name]
    a = pd.read_csv(RES / f"analysis_{f}.csv")
    a = a.rename(columns={f"drop_{real}": "drop_real", f"consistency_{real}": "cons_real", f"auc_{real}": "auc_real",
                          f"gap_{real}_vs_synth_photographic_lo": "gap_sp_lo",
                          f"gap_{real}_vs_synth_digital_lo": "gap_sd_lo"})
    a = a.rename(columns={"drop_synth_photographic": "drop_sp", "drop_synth_digital": "drop_sd",
                          "consistency_synth_photographic": "cons_sp", "consistency_synth_digital": "cons_sd"})
    a["set"] = set_name
    a["family"] = a["model"].map(FAMILY)
    a["domain"] = a["model"].map(DOMAIN)
    return a


A = {s: load(s) for s in SETS}

# ------------------------------------------------------------------ 1. per-model table
rows = []
for s, a in A.items():
    for (m, meth), g in a.groupby(["model", "method"]):
        u = g[g["usable"]]
        rows.append({"set": s, "model": m, "method": meth, "pairs_usable": len(u),
                     "auc_original": g["auc_original"].mean(), "auc_real": g["auc_real"].mean(),
                     "drop_real": u["drop_real"].mean(), "drop_sp": u["drop_sp"].mean(), "drop_sd": u["drop_sd"].mean(),
                     "cons_real": g["cons_real"].mean(), "cons_sp": g["cons_sp"].mean(), "cons_sd": g["cons_sd"].mean()})
pm = pd.DataFrame(rows)
say("# Full-run follow-up analysis\n")
say("drop_* = mean AUROC drop over usable pairs (original AUROC >= 0.60); cons_* = mean label-free rank "
    "consistency with the original (1 = scores unchanged). sp = synthetic photographic, sd = synthetic digital.")
table(pm[pm["method"] == "probe"].drop(columns="method"), "per_model_probe")
table(pm[pm["method"] == "zero_shot"].drop(columns="method"), "per_model_zero_shot")

# ------------------------------------------------------------------ 2. multiple comparisons
def holm(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m = len(idx)
    run = 0
    for r, i in enumerate(idx):
        run = max(run, min(1, (m - r) * p[i]))
        out[i] = run
    return out


def bh(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m = len(idx)
    prev = 1
    for r in range(m - 1, -1, -1):
        i = idx[r]
        prev = min(prev, p[i] * m / (r + 1))
        out[i] = prev
    return out


sc = pd.read_csv(RES / "summary_correlations.csv")
for col in ("p_pairs", "p_tau", "p_models", "p_instability"):
    sc[col + "_holm"] = holm(sc[col])
    sc[col + "_bh"] = bh(sc[col])
keep = ["set", "method", "real", "synthetic", "pairs", "rho_pairs", "p_pairs", "p_pairs_holm", "p_pairs_bh",
        "models", "rho_models", "p_models", "p_models_bh", "rho_instability_all", "p_instability", "p_instability_holm"]
say("\nCorrection is applied within each test family across all 16 rows (Holm = family-wise error; BH = false discovery rate).")
table(sc[keep], "summary_corrected")

# ------------------------------------------------------------------ 3. RQ3 strata
def strata(by):
    rows = []
    for s, a in A.items():
        u = a[(a["usable"]) & (a["method"] == "probe")]
        for k, g in u.groupby(by):
            rows.append({"set": s, by: k, "pairs": len(g), "drop_real": g["drop_real"].mean(),
                         "drop_sp": g["drop_sp"].mean(), "drop_sd": g["drop_sd"].mean(),
                         "gap_sp": (g["drop_real"] - g["drop_sp"]).mean(),
                         "sig_gap_sp": int((g["gap_sp_lo"] > 0).sum()), "sig_gap_sd": int((g["gap_sd_lo"] > 0).sum()),
                         "cons_real": g["cons_real"].mean(), "cons_sp": g["cons_sp"].mean()})
    return pd.DataFrame(rows)


say("\n## RQ3 - where the proxy misleads (linear probes, usable pairs)")
for by in ("pathology", "family", "domain"):
    table(strata(by), f"rq3_by_{by}")

# view: recompute AUROC drops per view from the scores (no bootstrap; point estimates)
def local_labels(csv, ref):
    class RD:
        def labels_csv(self, _):
            return pd.read_csv(csv)
    lab = pd.read_csv(csv)
    lab.columns = [c.replace("_", " ") if c.replace("_", " ") in P.PATHOLOGIES else c for c in lab.columns]
    class RD2:
        def labels_csv(self, _):
            return lab
    return P.photo_labels(RD2(), ref)


view_rows = []
for split, csv, reals in (("valid", ROOT / "data" / "valid_csv.csv", ["phone_oneplus"]),
                          ("train", ROOT / "data" / "chexphoto_train_labels.csv", ["phone_nokia"])):
    if not csv.exists():
        say(f"(no local labels for {split}; view analysis skipped)")
        continue
    labels = local_labels(csv, split)
    s = pd.read_csv(RES / f"scores_{split}.csv.gz")
    s = s[s["method"] == "probe"]
    s["view"] = np.where(s["key"].str.contains("frontal"), "frontal", "lateral")
    for (m, p, v), g in s.groupby(["model", "pathology", "view"]):
        w = g.pivot_table(index="key", columns="condition", values="score").dropna()
        w = w[w.index.isin(labels.index)]
        if len(w) < 20 or p not in labels.columns:
            continue
        y = labels.loc[w.index, p].values
        if y.sum() < 5 or (len(y) - y.sum()) < 5:
            continue
        auc = {c: P._auc(y, w[c].values) for c in w.columns}
        if auc["original"] < 0.60:
            continue
        for rc in reals:
            view_rows.append({"split": split, "view": v, "model": m, "pathology": p, "n": len(w),
                              "drop_real": auc["original"] - auc[rc],
                              "drop_sp": auc["original"] - auc["synth_photographic"],
                              "drop_sd": auc["original"] - auc["synth_digital"]})
if view_rows:
    vr = pd.DataFrame(view_rows)
    vsum = vr.groupby(["split", "view"]).agg(pairs=("n", "size"), median_n=("n", "median"),
                                             drop_real=("drop_real", "mean"), drop_sp=("drop_sp", "mean"),
                                             drop_sd=("drop_sd", "mean")).reset_index()
    say("\nView: point estimates only (no bootstrap); lateral views are fewer, so their pairs are noisier.")
    table(vsum, "rq3_by_view")

# ------------------------------------------------------------------ 4. RQ4 calibration
def emb_shift(split):
    meta, emb = P.load_embeddings(RES / "emb", f"eval_{split}")
    out = {}
    for m, X in emb.items():
        d = pd.DataFrame(X, index=pd.MultiIndex.from_frame(meta))
        o = d.xs("original", level="condition")
        for c in SYN:
            v = d.xs(c, level="condition").reindex(o.index).dropna()
            oo = o.loc[v.index].values
            out[(m, c)] = float(np.mean(1 - np.sum(oo * v.values, axis=1)))  # embeddings are unit-norm
    return out


SHIFT = {"valid": emb_shift("valid"), "train": emb_shift("train")}
FEATS = ["drop_sp", "drop_sd", "inst_sp", "inst_sd", "auc_original", "shift_sp", "shift_sd"]


def design(a, split):
    d = a[(a["usable"]) & (a["method"] == "probe")].copy()
    d["inst_sp"], d["inst_sd"] = 1 - d["cons_sp"], 1 - d["cons_sd"]
    d["shift_sp"] = d["model"].map(lambda m: SHIFT[split][(m, "synth_photographic")])
    d["shift_sd"] = d["model"].map(lambda m: SHIFT[split][(m, "synth_digital")])
    return d.reset_index(drop=True)


def fit_predict(tr, te, feats):
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
    mdl.fit(tr[feats].values, tr["drop_real"].values)
    return mdl.predict(te[feats].values)


def lomo(d, feats):
    pred = np.full(len(d), np.nan)
    for m in d["model"].unique():
        te = d["model"] == m
        pred[te] = fit_predict(d[~te], d[te], feats)
    return pred


def score(d, preds, n_boot=2000):
    """MAE with 95% bootstrap CI over model-pathology pairs, and the CI of its difference from the uncorrected
    (photographic) estimate. Pairs are resampled with replacement; leave-one-model-out predictions are fixed."""
    rows = []
    y = d["drop_real"].values
    base = np.abs(y - preds["constant (mean of other models)"])
    unc = np.abs(y - preds["uncorrected synthetic (photographic)"])
    idx = np.random.default_rng(P.SEED).integers(0, len(y), size=(n_boot, len(y)))
    for name, p in preds.items():
        e = np.abs(y - p)
        rho = spearmanr(y, p)[0] if np.std(p) > 0 else np.nan
        pw = wilcoxon(e, base).pvalue if name != "constant (mean of other models)" else np.nan
        mae_b, diff_b = e[idx].mean(1), (e - unc)[idx].mean(1)
        rows.append({"predictor": name, "MAE": e.mean(), "MAE_lo": np.percentile(mae_b, 2.5),
                     "MAE_hi": np.percentile(mae_b, 97.5), "diff_vs_uncorrected": (e - unc).mean(),
                     "diff_lo": np.percentile(diff_b, 2.5), "diff_hi": np.percentile(diff_b, 97.5),
                     "median_AE": np.median(e), "bias": (p - y).mean(),
                     "spearman_pred_vs_real": rho, "p_vs_constant": pw})
    return pd.DataFrame(rows)


say("\n## RQ4 - synthetic-to-real calibration (linear probes, usable pairs)")
say("Target: real AUROC drop of each model-pathology pair. Leave-one-model-out: the predictor never sees the "
    "target model. Features use only digital and synthetic images (no real photo): synthetic AUROC drops, "
    "label-free instability (1 - rank consistency), original AUROC, and the model's mean embedding shift "
    "(cosine distance original vs synthetic). p_vs_constant: Wilcoxon signed-rank test of absolute errors.")
for s, split in (("valid_oneplus", "valid"), ("train_nokia", "train"), ("train_iphone", "train")):
    d = design(A[s], split)
    preds = {"uncorrected synthetic (photographic)": d["drop_sp"].values,
             "uncorrected synthetic (digital)": d["drop_sd"].values}
    const = np.full(len(d), np.nan)
    for m in d["model"].unique():
        te = d["model"] == m
        const[te] = d.loc[~te, "drop_real"].mean()
    preds["constant (mean of other models)"] = const
    preds["linear on synthetic drops"] = lomo(d, ["drop_sp", "drop_sd"])
    preds["linear on label-free instability"] = lomo(d, ["inst_sp", "inst_sd"])
    preds["ridge, all features"] = lomo(d, FEATS)
    r = score(d, preds)
    r.insert(0, "set", s)
    r.insert(1, "pairs", len(d))
    table(r, f"rq4_lomo_{s}")

# cross-phone transfer: fit on all valid OnePlus pairs, apply unchanged to train Nokia / iPhone
dv = design(A["valid_oneplus"], "valid")
rows = []
for s in ("train_nokia", "train_iphone"):
    dt = design(A[s], "train")
    for name, feats in (("linear on label-free instability", ["inst_sp", "inst_sd"]), ("ridge, all features", FEATS)):
        p = fit_predict(dv, dt, feats)
        e = np.abs(dt["drop_real"].values - p)
        rows.append({"target": s, "predictor": name, "MAE": e.mean(), "bias": (p - dt["drop_real"]).mean(),
                     "spearman_pred_vs_real": spearmanr(dt["drop_real"], p)[0]})
    for name, p in (("uncorrected synthetic (photographic)", dt["drop_sp"].values),
                    ("constant (valid mean)", np.full(len(dt), dv["drop_real"].mean()))):
        e = np.abs(dt["drop_real"].values - p)
        rows.append({"target": s, "predictor": name, "MAE": e.mean(), "bias": (p - dt["drop_real"]).mean(),
                     "spearman_pred_vs_real": spearmanr(dt["drop_real"], p)[0] if np.std(p) > 0 else np.nan})
say("\nCross-phone transfer: fitted on all valid (OnePlus, radiologist labels), applied unchanged to train sets.")
table(pd.DataFrame(rows), "rq4_transfer_oneplus_to_train")

(OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
print(f"\nwrote {OUT}")
