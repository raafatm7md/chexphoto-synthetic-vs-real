"""Build chexphoto_synthetic_vs_real.ipynb with pipeline.py embedded via %%writefile."""
import json
from pathlib import Path

here = Path(__file__).parent
code = (here / "pipeline.py").read_text(encoding="utf-8")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def py(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Synthetic vs real robustness of chest X-ray foundation models

Same radiograph, four versions: digital original (CheXpert Plus), real phone photo(s) (CheXphoto natural:
OnePlus / Nokia / iPhone), and the two synthetic transforms shipped with CheXphoto. Seven image models,
zero-shot and linear probes. Does synthetic robustness predict real robustness, and how big is the gap?

**Data rules (Stanford AIMI Research Use Agreement)** - keep this notebook **Private**, never add the images as a
Kaggle Dataset, never share the notebook or its outputs with images. Images are downloaded from Redivis to
`/tmp`, embedded, and deleted batch by batch; only embeddings and tables are saved to `/kaggle/working`.

**Settings before running:** Accelerator = GPU T4 (x1 or x2), Internet = On.
"""),
    py("""
import torch, shutil, os
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("free /tmp GB:", round(shutil.disk_usage('/tmp').free / 2**30, 1))
print("free /kaggle/working GB:", round(shutil.disk_usage('/kaggle/working').free / 2**30, 1))
"""),
    py("""
!pip install -q redivis open_clip_torch sentencepiece
"""),
    md("""
### Sign in to Redivis
Run the next cell. It prints a link: open it, sign in with **your own** Redivis account and approve.
(Optional, for an unattended *Save & Run All*: create a Redivis API token yourself, add it under
*Add-ons -> Secrets* as `REDIVIS_API_TOKEN`; the cell picks it up. Never paste a token into the code.)
"""),
    py("""
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["REDIVIS_API_TOKEN"] = UserSecretsClient().get_secret("REDIVIS_API_TOKEN")
    print("using REDIVIS_API_TOKEN from Kaggle Secrets")
except Exception:
    print("no secret found - an OAuth link will appear below")
import redivis
print(redivis.user("aimi").dataset("chexphoto:2qwg:v1_0").table("valid_csv:3xty").to_pandas_dataframe(max_results=2))
"""),
    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
     "source": ["%%writefile pipeline.py\n"] + code.splitlines(keepends=True)},
    md("""
### Quick check (about 5 minutes)
Runs every stage on 12 keys per split. Results go to `/kaggle/working/check` and can be deleted after.
"""),
    py("""
import importlib, pipeline as P
importlib.reload(P)
P.run('/kaggle/working/check', '/tmp/chx_check', limit_keys=12, shard_keys=12, batch=24, workers=8)
"""),
    md("""
### Full run - unattended and resumable
Run it with **Save Version -> Save & Run All (Commit)**: it runs on Kaggle's servers, so it keeps going if your
computer sleeps or disconnects (needs the `REDIVIS_API_TOKEN` secret above, since nobody is there to click the
sign-in link). Each version embeds for at most 10.5 hours, then stops cleanly and saves what it finished.

**To continue in a new version:** *Add Input -> Your Work -> Notebooks ->* this notebook (its latest output), then
Save & Run All again. The cell below copies the finished shards back and skips them. When everything is embedded,
the same run does the analysis and writes `summary_correlations.csv`.
"""),
    py("""
import importlib, pipeline as P
importlib.reload(P)
P.restore_shards('/kaggle/working/results', '/kaggle/input')
summary = P.run('/kaggle/working/results', '/tmp/chx', n_probe=5000, shard_keys=400, batch=64, workers=16,
                max_hours=10.5)
print("ANALYSIS DONE" if summary is not None else "NOT FINISHED YET - attach this version's output as input and run again")
"""),
    py("""
import shutil
shutil.make_archive('/kaggle/working/results_tables', 'zip', '/kaggle/working/results')
print("download /kaggle/working/results_tables.zip from the Output panel (tables and embeddings only, no images)")
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = here / "chexphoto_synthetic_vs_real.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out)
