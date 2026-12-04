# Synthetic corruptions vs smartphone-captured chest X-rays

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24845762.svg)](https://doi.org/10.5281/zenodo.24845762)

Code and aggregate results for the paper:

> R. M. Elmenayar. *Synthetic corruptions underestimate the smartphone-photo robustness gap of chest X-ray foundation models: a matched evaluation on CheXphoto.* (manuscript in preparation)

The study asks whether synthetic photo-like corruptions predict how chest X-ray foundation models behave on real smartphone photographs of the same radiographs. Using CheXphoto, every radiograph is scored in four matched versions: original, real phone photo, synthetic photographic and synthetic digital.

**Main finding:** real photographs reduce linear-probe AUROC by 0.036–0.047. Synthetic versions reduce it by only 0.002–0.006. The underestimate behaves like a near-constant offset of about 0.04 AUROC. Training probes on synthetic versions does not close the gap; training on real photographs from one phone does on two others.

## Repository layout

| Path | What it is |
| --- | --- |
| `kaggle/pipeline.py` | Full pipeline: data access (Redivis), embedding of 7 frozen encoders, linear probes and zero-shot scoring, AUROC, patient-bootstrap gaps, correlations |
| `kaggle/build_notebook.py` | Builds the Kaggle notebook from `pipeline.py` |
| `kaggle/chexphoto_synthetic_vs_real.ipynb` | Notebook run on a Kaggle T4 GPU (resumable, time-budgeted) |
| `scripts/analysis_full.py` | Follow-up analysis: per-model tables, Holm/BH correction, RQ3 subgroups, RQ4 leave-one-model-out calibration |
| `scripts/probe_training_source.py` | Retrains the probes on original, synthetic or real-photo versions (from saved embeddings, CPU only) and compares their real-photo drop |
| `scripts/sensitivity_full.py` | Sensitivity of the findings to the AUROC usability threshold and to the handling of uncertain labels |
| `results_kaggle/` | Aggregate results only: per model × method × pathology AUROC, drops, bootstrap CIs, correlations, and RQ3/RQ4 tables (`analysis_full/report.md` summarises them); `extra/` holds the training-source and sensitivity results |

## Models

BiomedCLIP, XrayCLIP, XraySigLIP, PubMedCLIP, OpenAI CLIP ViT-B/16, RAD-DINO and DINOv2-base. All are used frozen, with weights from the Hugging Face Hub (IDs in `kaggle/pipeline.py`, `MODELS`).

## Data (not included)

The data come from Stanford AIMI and are **not** redistributed here:

- [CheXphoto](https://stanfordaimi.azurewebsites.net/datasets) v1.0 (evaluation: original, phone and synthetic versions)
- [CheXpert Plus](https://stanfordaimi.azurewebsites.net/datasets) (5,000 clean training images for the linear probes)

You need your own access under the Stanford AIMI research use agreement. The pipeline reads the data through [Redivis](https://redivis.com). It authenticates with OAuth, or with a `REDIVIS_API_TOKEN` stored as a Kaggle Secret. Never put a token in the code.

Per-image scores, embeddings and image manifests are also left out, because they are derived from the restricted images.

## Reproducing

1. Get access to CheXphoto and CheXpert Plus on Redivis.
2. Upload `kaggle/chexphoto_synthetic_vs_real.ipynb` to Kaggle, choose a T4 GPU and run it. If the time budget ends before the run finishes, attach the version's output as input and run it again; finished shards are restored.
3. Download the notebook output into a folder named `results_kaggle/`. For the view analysis, also add CheXphoto's `valid.csv` (as `data/valid_csv.csv`) and train labels (as `data/chexphoto_train_labels.csv`).
4. Run the follow-up analysis from the repository root:

```
pip install -r requirements.txt
python -I scripts/analysis_full.py .
python -I scripts/probe_training_source.py .
python -I scripts/sensitivity_full.py .
```

The last two read the saved embeddings and per-image scores from the Kaggle output (`results_kaggle/emb`, `scores_*.csv.gz`).

## Citation

If you use this code, please cite the paper (details to be added), this software (DOI [10.5281/zenodo.24845762](https://doi.org/10.5281/zenodo.24845762), all versions) and the CheXphoto and CheXpert Plus datasets.

## License

Code: MIT (see `LICENSE`). The datasets are covered by their own Stanford AIMI terms.
