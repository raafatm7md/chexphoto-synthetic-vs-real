"""Synthetic-vs-real robustness pipeline for Kaggle (GPU) or local smoke tests.

All data is pulled straight from Stanford AIMI (Redivis) into temporary disk,
embedded, and deleted batch by batch; only embeddings, scores and tables are kept.
No images are written to /kaggle/working and nothing is uploaded anywhere.

Stages (each resumable):
  1. eval sets  : CheXphoto valid (234 keys, radiologist labels) and CheXphoto
                  train (~10,500 keys, report labels): original PNG from CheXpert
                  Plus + phone photo(s) + the two shipped synthetic transforms
  2. probe set  : CheXpert Plus training PNGs from patients in neither eval set
  3. scores     : zero-shot (text models) and linear probes (all models)
  4. analysis   : AUROC per condition, absolute gap with patient bootstrap CI,
                  synthetic-vs-real correlations (pair and model level),
                  label-free rank consistency
"""
import base64
import gc
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile

# A few source files are truncated as distributed (the MD5 matches Redivis, so it is not a download
# error). Decode them anyway and log each one (truncated_<tag>.csv) so they can be reported or excluded.
ImageFile.LOAD_TRUNCATED_IMAGES = True

PATHOLOGIES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural_Effusion"]
TEXT_NAMES = {"Atelectasis": "atelectasis", "Cardiomegaly": "cardiomegaly", "Consolidation": "consolidation",
              "Edema": "pulmonary edema", "Pleural_Effusion": "pleural effusion"}
U_ONES = {"Atelectasis", "Edema"}
MODELS = {  # name: (kind, ref, zero-shot scheme or None for image-only)
    "biomedclip": ("open_clip", "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "pos_vs_normal"),
    "xrayclip": ("hf", "StanfordAIMI/XrayCLIP__vit-b-16__laion2b-s34b-b88k", "pair_single"),
    "xraysiglip": ("hf", "StanfordAIMI/XraySigLIP__vit-b-16-siglip-512__webli", None),  # text tower misaligned
    "pubmedclip": ("hf", "flaviagiammarino/pubmed-clip-vit-base-patch32", "pos_vs_normal"),
    "openai_clip": ("hf", "openai/clip-vit-base-patch16", "pos_only"),
    "rad_dino": ("image_only", "microsoft/rad-dino", None),
    "dinov2": ("image_only", "facebook/dinov2-base", None),
}
CHEXPHOTO = "chexphoto:2qwg:v1_0"
CHEXPERT_PLUS = "chexpert_plus:5yyj:v1_0"
SEED = 13


# ---------------------------------------------------------------- data access
def md5_b64(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


class Redivis:
    def __init__(self):
        import redivis
        user = redivis.user("aimi")
        self.photo = user.dataset(CHEXPHOTO)
        self.plus = user.dataset(CHEXPERT_PLUS)
        self.tables = {
            "photo_valid": self.photo.table("valid:hzw4"),
            "photo_train": self.photo.table("train:pbtn"),
            "png_valid": self.plus.table("png_valid:41v9"),
            "png_train": self.plus.table("png_train:s6cj"),
        }
        self.index = {}

    def file_index(self, name):
        if name not in self.index:
            df = self.tables[name].to_pandas_dataframe().astype({"file_name": str, "md5_hash": str})
            self.index[name] = df.set_index("file_name")
        return self.index[name]

    def fetch(self, table, file_name, dest_dir):
        """Download one file to dest_dir/file_name, verify MD5, retry on failure."""
        dest = Path(dest_dir) / file_name
        md5 = self.file_index(table).loc[file_name, "md5_hash"]
        if dest.exists() and md5_b64(dest) == md5:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                got = Path(self.tables[table].file(file_name).download(str(dest.parent) + "/", overwrite=True, progress=False))
                if got.resolve() != dest.resolve():
                    got.replace(dest)
                if md5_b64(dest) == md5:
                    return dest
            except Exception:
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"download failed: {table}/{file_name}")

    def labels_csv(self, ref):
        return self.photo.table(ref).to_pandas_dataframe()


# ---------------------------------------------------------------- models
def norm(x):
    if not torch.is_tensor(x):
        x = x.pooler_output if getattr(x, "pooler_output", None) is not None else x[0]
    return x / x.norm(dim=-1, keepdim=True)


class Model:
    def __init__(self, name, device):
        kind, ref, self.scheme = MODELS[name]
        self.name, self.kind, self.device = name, kind, device
        if kind == "open_clip":
            import open_clip
            self.model, self.pre = open_clip.create_model_from_pretrained(ref)
            self.tok = open_clip.get_tokenizer(ref)
        elif kind == "hf":
            from transformers import AutoModel, AutoProcessor
            self.model = AutoModel.from_pretrained(ref)
            self.proc = AutoProcessor.from_pretrained(ref)
            self.siglip = "siglip" in self.model.config.model_type
        else:
            from transformers import AutoImageProcessor, AutoModel
            self.model = AutoModel.from_pretrained(ref)
            self.proc = AutoImageProcessor.from_pretrained(ref)
        self.model = self.model.to(device).eval()

    @torch.no_grad()
    def image(self, imgs, pool=None):
        if self.kind == "open_clip":
            pre = list(pool.map(self.pre, imgs)) if pool else [self.pre(i) for i in imgs]
            x = torch.stack(pre).to(self.device)
            out = self.model.encode_image(x)
        else:
            inp = self.proc(images=imgs, return_tensors="pt").to(self.device)
            out = self.model.get_image_features(**inp) if self.kind == "hf" else self.model(**inp).pooler_output
        return norm(out).float().cpu().numpy()

    @torch.no_grad()
    def text(self, texts):
        if self.kind == "open_clip":
            out = self.model.encode_text(self.tok(texts, context_length=256).to(self.device))
        else:
            kw = {"padding": "max_length", "max_length": 64} if self.siglip else {"padding": True}
            inp = self.proc(text=texts, return_tensors="pt", truncation=True, **kw).to(self.device)
            out = self.model.get_text_features(**inp)
        return norm(out).float().cpu().numpy()


def text_bank(m):
    pos_t = ["{}", "chest x-ray showing {}", "findings consistent with {}", "there is {}", "{} is present"]
    neg_t = ["no {}", "chest x-ray with no {}", "no evidence of {}", "there is no {}", "{} is absent"]
    unit = lambda v: v / np.linalg.norm(v)
    bank = {}
    for p, n in TEXT_NAMES.items():
        pos, neg = m.text([t.format(n) for t in pos_t]), m.text([t.format(n) for t in neg_t])
        bank[p] = {"pos1": pos[1], "neg1": neg[1], "pos": unit(pos.mean(0)), "neg": unit(neg.mean(0))}
    bank["_normal"] = unit(m.text(["no acute cardiopulmonary process", "normal chest x-ray", "the lungs are clear"]).mean(0))
    return bank


def zero_shot(feats, bank, p, scheme):
    t = bank[p]
    return {"pair_single": feats @ t["pos1"] - feats @ t["neg1"],
            "pos_only": feats @ t["pos"],
            "pos_vs_normal": feats @ t["pos"] - feats @ bank["_normal"]}[scheme]


_END = {".jpg": bytes([0xFF, 0xD9]), ".jpeg": bytes([0xFF, 0xD9]), ".png": b"IEND" + bytes([0xAE, 0x42, 0x60, 0x82])}


def is_truncated(path):
    """True if the file lacks its format's end marker (JPEG EOI / PNG IEND)."""
    end = _END.get(Path(path).suffix.lower())
    if end is None:
        return False
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 64))
        return end not in f.read()


def load_image(path):
    """Returns (RGB image resized so the short side is 512, truncated flag)."""
    trunc = is_truncated(path)
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 512 / min(w, h)
    return im.resize((round(w * s), round(h * s)), Image.BICUBIC), trunc


# ---------------------------------------------------------------- stage 1/2: embeddings
def eval_manifest(rd, split):
    """Rows: key, patient, condition, table, file_name. Conditions present per key vary (iphone subset)."""
    idx = rd.file_index(f"photo_{split}")
    rows = []
    for fn in idx.index:
        parts = fn.split("/")
        k = "/".join(parts[-3:]).rsplit(".", 1)[0]
        cond = {"natural/oneplus": "phone_oneplus", "natural/nokia": "phone_nokia", "natural/iphone": "phone_iphone",
                "synthetic/photographic": "synth_photographic", "synthetic/digital": "synth_digital"}.get("/".join(parts[:-3]))
        if cond:
            rows.append({"key": k, "condition": cond, "table": f"photo_{split}", "file_name": fn})
    m = pd.DataFrame(rows)
    png = rd.file_index(f"png_{split}")
    keys = sorted(set(m["key"]) & {f.rsplit(".", 1)[0] for f in png.index})
    m = m[m["key"].isin(keys)]
    m = pd.concat([m, pd.DataFrame({"key": keys, "condition": "original", "table": f"png_{split}",
                                    "file_name": [k + ".png" for k in keys]})])
    m["patient"] = m["key"].str.split("/").str[0]
    return m.sort_values(["key", "condition"]).reset_index(drop=True)


def restore_shards(work_dir, input_root="/kaggle/input"):
    """Copy finished shards (and truncated-file logs) from an earlier version's output attached as input,
    so a new run continues where the last one stopped. Never overwrites a file already in work_dir."""
    dst_root = Path(work_dir) / "emb"
    n = 0
    import glob  # glob.glob follows symlinks; Path.glob("**") does not, and Kaggle mounts inputs via symlinks
    for f in map(Path, glob.glob(f"{input_root}/**/results/emb/**/*", recursive=True)):
        if not f.is_file() or ".partial." in f.name:
            continue
        rel = f.as_posix().rsplit("/results/emb/", 1)[1]
        dst = dst_root / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            n += 1
    print(f"restored {n} file(s) from earlier output in {input_root}", flush=True)
    return n


class OutOfTime(Exception):
    pass


def embed_manifest(rd, manifest, models, out_dir, tmp_dir, tag, shard_keys=400, batch=32, workers=8, deadline=None):
    """Download a shard of keys, embed every image with every model, save, delete images.
    Raises OutOfTime before starting a shard once time.time() > deadline (finished shards stay on disk)."""
    out_dir = Path(out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = manifest["key"].drop_duplicates().tolist()
    shards = [keys[i:i + shard_keys] for i in range(0, len(keys), shard_keys)]
    for si, sk in enumerate(shards):
        target = out_dir / f"shard_{si:04d}.npz"
        if target.exists():
            continue
        if deadline and time.time() > deadline:
            raise OutOfTime(f"{tag}: stopped before shard {si + 1}/{len(shards)}")
        t0 = time.time()
        part = manifest[manifest["key"].isin(set(sk))].reset_index(drop=True)
        shard_tmp = Path(tmp_dir) / f"{tag}_{si}"
        with ThreadPoolExecutor(max_workers=workers) as ex:
            paths = list(ex.map(lambda r: rd.fetch(r.table, r.file_name, shard_tmp), part.itertuples()))
        t1 = time.time()
        feats = {m.name: [] for m in models}
        trunc = []
        # decode/resize in threads and prefetch the next batch while the GPU embeds the current one
        with ThreadPoolExecutor(max_workers=workers) as ex:
            nxt = [ex.submit(load_image, p) for p in paths[:batch]]
            for i in range(0, len(paths), batch):
                loaded = [f.result() for f in nxt]
                nxt = [ex.submit(load_image, p) for p in paths[i + batch:i + 2 * batch]]
                imgs = [im for im, _ in loaded]
                trunc += [i + j for j, (_, t) in enumerate(loaded) if t]
                for m in models:
                    feats[m.name].append(m.image(imgs, ex))
        tmp = target.with_name(target.stem + ".partial.npz")  # rename after writing: a crash never leaves a half shard
        np.savez(tmp, key=part["key"].values, condition=part["condition"].values,
                 **{n: np.concatenate(v) for n, v in feats.items()})
        tmp.replace(target)
        if trunc:
            log = out_dir.parent / f"truncated_{tag}.csv"
            part.loc[trunc, ["key", "condition", "table", "file_name"]].to_csv(
                log, mode="a", header=not log.exists(), index=False)
            print(f"[{tag}] shard {si + 1}: {len(trunc)} truncated source file(s) decoded and logged to {log.name}", flush=True)
        shutil.rmtree(shard_tmp, ignore_errors=True)
        print(f"[{tag}] shard {si + 1}/{len(shards)}: {len(part)} images, download {t1 - t0:.0f}s, "
              f"embed {time.time() - t1:.0f}s", flush=True)


def load_embeddings(out_dir, tag):
    parts = [np.load(f, allow_pickle=True) for f in sorted((Path(out_dir) / tag).glob("shard_[0-9][0-9][0-9][0-9].npz"))]
    meta = pd.DataFrame({"key": np.concatenate([p["key"] for p in parts]),
                         "condition": np.concatenate([p["condition"] for p in parts])})
    names = [n for n in parts[0].files if n not in ("key", "condition")]
    return meta, {n: np.concatenate([p[n] for p in parts]) for n in names}


# ---------------------------------------------------------------- labels
def photo_labels(rd, ref):
    lab = rd.labels_csv(ref).astype({"Path": str})
    lab["key"] = lab["Path"].str.extract(r"(patient\d+/study\d+/view\d+_\w+)\.jpg")[0]
    lab = lab.drop_duplicates("key").set_index("key")
    out = pd.DataFrame(index=lab.index)
    for p in PATHOLOGIES:
        v = pd.to_numeric(lab[p], errors="coerce").fillna(0)
        out[p] = np.where(v == -1, 1 if p in U_ONES else 0, v).astype(int)
    return out


def plus_impression_labels(rd, keys, cache_dir):
    t = rd.plus.table("chexpert_labels:pmec")
    path = Path(cache_dir) / "impression_fixed.json"
    if not path.exists():
        t.file("impression_fixed.json").download(str(cache_dir) + "/", overwrite=True, progress=False)
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["path_to_image"].replace("train/", "").rsplit(".", 1)[0]] = r
    y = {}
    for p in PATHOLOGIES:
        col, vals = p.replace("_", " "), []
        for k in keys:
            v = rows.get(k, {}).get(col)
            v = 0 if v is None or (isinstance(v, float) and np.isnan(v)) else v
            vals.append(int(1 if v == -1 and p in U_ONES else (0 if v == -1 else v)))
        y[p] = np.array(vals)
    return y


# ---------------------------------------------------------------- stage 3: scores
def probe_manifest(rd, exclude_patients, n, seed=SEED):
    idx = rd.file_index("png_train").reset_index()
    idx["key"] = idx["file_name"].str.rsplit(".", n=1).str[0]
    idx["patient"] = idx["key"].str.split("/").str[0]
    idx = idx[~idx["patient"].isin(exclude_patients)]
    pick = idx.sample(frac=1, random_state=seed).drop_duplicates("patient").head(n)
    return pd.DataFrame({"key": pick["key"], "condition": "train", "table": "png_train",
                         "file_name": pick["file_name"], "patient": pick["patient"]}).reset_index(drop=True)


def compute_scores(models_meta, eval_meta, eval_emb, probe_meta, probe_emb, probe_y, banks):
    """Long table: model, method, key, condition, pathology, score."""
    from sklearn.linear_model import LogisticRegressionCV
    rows = []
    for name in eval_emb:
        X = eval_emb[name]
        scheme = MODELS[name][2]
        if scheme is not None and name in banks:
            for p in PATHOLOGIES:
                s = zero_shot(X, banks[name], p, scheme)
                rows.append(pd.DataFrame({"model": name, "method": "zero_shot", "key": eval_meta["key"],
                                          "condition": eval_meta["condition"], "pathology": p, "score": s}))
        for p in PATHOLOGIES:
            minority = int(min(probe_y[p].sum(), len(probe_y[p]) - probe_y[p].sum()))
            if minority < 2:
                print(f"[{name}] probe skipped for {p}: only {minority} minority examples", flush=True)
                continue
            clf = LogisticRegressionCV(Cs=np.logspace(-3, 2, 8), cv=min(5, minority), scoring="roc_auc",
                                       max_iter=3000, class_weight="balanced").fit(probe_emb[name], probe_y[p])
            rows.append(pd.DataFrame({"model": name, "method": "probe", "key": eval_meta["key"],
                                      "condition": eval_meta["condition"], "pathology": p,
                                      "score": clf.decision_function(X)}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- stage 4: analysis
def _auc(y, s):
    """AUROC via the Mann-Whitney rank formula (ties get average ranks, same value as sklearn's
    roc_auc_score) - several times faster, which matters inside the bootstrap."""
    from scipy.stats import rankdata
    y = np.asarray(y)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def analyse(scores, labels, real_conds, synth_conds=("synth_photographic", "synth_digital"),
            n_boot=1000, min_auc=0.60, seed=SEED):
    """Per model x method x pathology: AUROC per condition on the keys that have every needed condition,
    drop vs original, and patient-bootstrap CI of the gap (real drop - synthetic drop)."""
    rng = np.random.default_rng(seed)
    out = []
    conds = ["original", *real_conds, *synth_conds]
    for (m, meth, p), g in scores.groupby(["model", "method", "pathology"]):
        w = g.pivot_table(index="key", columns="condition", values="score")
        w = w.dropna(subset=[c for c in conds if c in w.columns])
        w = w[[c for c in conds if c in w.columns]]
        y = labels.loc[w.index, p].values
        if len(w) < 10 or y.min() == y.max():
            continue  # AUROC undefined: no positives or no negatives for this pathology
        pat = w.index.str.split("/").str[0].values
        aucs = {c: _auc(y, w[c].values) for c in w.columns}
        row = {"model": m, "method": meth, "pathology": p, "n": len(w), "pos": int(y.sum()), **{f"auc_{c}": a for c, a in aucs.items()}}
        upat = np.unique(pat)
        groups = {u: np.where(pat == u)[0] for u in upat}
        for rc in real_conds:
            row[f"drop_{rc}"] = aucs["original"] - aucs[rc]
            for sc in synth_conds:
                row[f"drop_{sc}"] = aucs["original"] - aucs[sc]
                gaps = []
                for _ in range(n_boot):
                    ii = np.concatenate([groups[u] for u in rng.choice(upat, len(upat))])
                    yb = y[ii]
                    if yb.min() == yb.max():
                        continue
                    o = _auc(yb, w["original"].values[ii])
                    gaps.append((o - _auc(yb, w[rc].values[ii])) - (o - _auc(yb, w[sc].values[ii])))
                row[f"gap_{rc}_vs_{sc}"] = row[f"drop_{rc}"] - row[f"drop_{sc}"]
                gaps = [g for g in gaps if np.isfinite(g)]
                row[f"gap_{rc}_vs_{sc}_lo"], row[f"gap_{rc}_vs_{sc}_hi"] = (
                    np.percentile(gaps, [2.5, 97.5]) if len(gaps) >= 20 else (np.nan, np.nan))
        # label-free rank consistency with the original
        from scipy.stats import spearmanr
        for c in w.columns:
            if c != "original":
                row[f"consistency_{c}"] = spearmanr(w["original"], w[c])[0]
        out.append(row)
    res = pd.DataFrame(out)
    res["usable"] = res["auc_original"] >= min_auc if len(res) else []
    return res


def correlations(res, real_cond, synth_conds=("synth_photographic", "synth_digital")):
    from scipy.stats import kendalltau, spearmanr
    lines = []
    for meth, g in res.groupby("method"):
        u = g[g["usable"]]
        for sc in synth_conds:
            if len(u) >= 4:
                r, pr = spearmanr(u[f"drop_{sc}"], u[f"drop_{real_cond}"])
                t, pt = kendalltau(u[f"drop_{sc}"], u[f"drop_{real_cond}"])
            else:
                r = pr = t = pt = np.nan
            mm = u.groupby("model")[[f"drop_{sc}", f"drop_{real_cond}"]].mean()
            rm, pm = spearmanr(mm.iloc[:, 0], mm.iloc[:, 1]) if len(mm) >= 4 else (np.nan, np.nan)
            ci = g.assign(i_s=1 - g[f"consistency_{sc}"], i_r=1 - g[f"consistency_{real_cond}"])
            rc, pc = spearmanr(ci["i_s"], ci["i_r"])
            lines.append({"method": meth, "real": real_cond, "synthetic": sc, "pairs": len(u),
                          "mean_real_drop": u[f"drop_{real_cond}"].mean(), "mean_synth_drop": u[f"drop_{sc}"].mean(),
                          "mean_gap": u[f"gap_{real_cond}_vs_{sc}"].mean(),
                          "pairs_gap_ci_above_0": int((u[f"gap_{real_cond}_vs_{sc}_lo"] > 0).sum()),
                          "rho_pairs": r, "p_pairs": pr, "tau_pairs": t, "p_tau": pt,
                          "models": len(mm), "rho_models": rm, "p_models": pm,
                          "rho_instability_all": rc, "p_instability": pc})
    return pd.DataFrame(lines)


def analyse_split(work_dir, split, scores, labels, real_sets):
    """Run analyse + correlations for each real-photo set of one split. A set is skipped when one of its
    conditions has no images (e.g. phone_iphone in a small smoke-test sample)."""
    present = set(scores["condition"].unique())
    out = []
    for rc in real_sets:
        tag = f"{split}_{'+'.join(rc)}"
        missing = [c for c in rc if c not in present]
        if missing:
            print(f"[{tag}] skipped: no images for {missing}", flush=True)
            continue
        res = analyse(scores, labels, rc)
        res.to_csv(work_dir / f"analysis_{tag}.csv", index=False)
        if res.empty:
            print(f"[{tag}] skipped: no pathology with both positives and negatives", flush=True)
            continue
        for c in rc:
            cor = correlations(res, c)
            cor.insert(0, "set", tag)
            out.append(cor)
    return out


# ---------------------------------------------------------------- driver
def run(work_dir, tmp_dir, model_names=None, n_probe=5000, limit_keys=None, shard_keys=400, batch=32, workers=8,
        max_hours=None):
    """limit_keys: keep only the first N keys per eval split (smoke tests).
    max_hours: stop embedding cleanly after this long (returns None); run again to continue from the saved shards."""
    deadline = time.time() + max_hours * 3600 if max_hours else None
    try:
        return _run(work_dir, tmp_dir, model_names, n_probe, limit_keys, shard_keys, batch, workers, deadline)
    except OutOfTime as e:
        print(f"TIME BUDGET REACHED - {e}. Embeddings so far are saved; run again to continue.", flush=True)
        return None


def _run(work_dir, tmp_dir, model_names, n_probe, limit_keys, shard_keys, batch, workers, deadline):
    work_dir, tmp_dir = Path(work_dir), Path(tmp_dir)
    for d in (work_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = model_names or list(MODELS)
    print(f"device={device}, models={names}", flush=True)
    rd = Redivis()

    models = []
    for n in names:
        t0 = time.time()
        models.append(Model(n, device))
        print(f"loaded {n} in {time.time() - t0:.0f}s", flush=True)
    banks = {m.name: text_bank(m) for m in models if MODELS[m.name][2] is not None}

    manifests = {}
    for split in ("valid", "train"):
        m = eval_manifest(rd, split)
        if limit_keys:
            m = m[m["key"].isin(m["key"].drop_duplicates().head(limit_keys))]
        manifests[split] = m
        m.to_csv(work_dir / f"manifest_{split}.csv", index=False)
        print(f"{split}: {m['key'].nunique()} keys, {len(m)} images; conditions {m['condition'].value_counts().to_dict()}", flush=True)
        embed_manifest(rd, m, models, work_dir / "emb", tmp_dir, f"eval_{split}", shard_keys, batch, workers, deadline)

    # probe set: never a patient from either eval split
    exclude = set(eval_manifest(rd, "valid")["patient"]) | set(eval_manifest(rd, "train")["patient"])
    pm = probe_manifest(rd, exclude, n_probe if not limit_keys else limit_keys * 4)
    pm.to_csv(work_dir / "manifest_probe.csv", index=False)
    embed_manifest(rd, pm, models, work_dir / "emb", tmp_dir, "probe", shard_keys, batch, workers, deadline)
    del models
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    probe_meta, probe_emb = load_embeddings(work_dir / "emb", "probe")
    probe_y = plus_impression_labels(rd, probe_meta["key"].tolist(), tmp_dir)
    labels = {"valid": photo_labels(rd, "valid_csv:3xty"), "train": photo_labels(rd, "train_csv:4zc3")}
    real = {"valid": [["phone_oneplus"]], "train": [["phone_nokia"], ["phone_nokia", "phone_iphone"]]}

    summary = []
    for split in ("valid", "train"):
        meta, emb = load_embeddings(work_dir / "emb", f"eval_{split}")
        scores = compute_scores(None, meta, emb, probe_meta, probe_emb, probe_y, banks)
        scores.to_csv(work_dir / f"scores_{split}.csv.gz", index=False)
        summary += analyse_split(work_dir, split, scores, labels[split], real[split])
    if not summary:
        print("no analysable model-pathology pairs (too few keys or no positives)", flush=True)
        return pd.DataFrame()
    summary = pd.concat(summary, ignore_index=True)
    summary.to_csv(work_dir / "summary_correlations.csv", index=False)
    print(summary.round(3).to_string(), flush=True)
    return summary
