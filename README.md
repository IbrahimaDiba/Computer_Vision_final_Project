# Pseudo-Colourisation vs. Greyscale Medical Image Segmentation

Code, splits, and experimental results comparing original greyscale, CLAHE-enhanced greyscale, and pseudo-colourised radiographs on classical segmentation (Otsu, adaptive thresholding, K-means) and a controlled U-Net trained across three random seeds (`42`, `123`, `2026`).

## Repository Layout

- `splits/`: fixed patient-grouped splits (`train.csv`, `val.csv`, `test.csv`, `all_samples.csv`).
- `src/preprocessing/transforms.py`: colour-space conversion, CLAHE, histogram matching, image quality metrics, and LUT check.
- `src/segmentation/classical.py`: per-channel thresholding (Otsu, adaptive) and K-means clustering.
- `src/segmentation/unet.py`: 4-level U-Net, BCE + Soft Dice loss, and seeding helpers.
- `src/evaluation/metrics.py`: Dice, IoU, Hausdorff (HD / HD95), precision, recall, and paired statistical tests.
- `scripts/`: runnable scripts for data inspection, LUT verification, dataset preparation, baselines, U-Net training, and error analysis.
- `results/figures/` and `results/tables/`: saved plots and CSV metrics.
- `dataset_card.md`: dataset sources, LUT findings, and binary mask construction.
- `proposal/proposal_and_lit_review.md`: research proposal and literature review.
- `paper/paper.md`: full manuscript.

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS with Homebrew Python, if `pyexpat` fails to load, prefix python commands with `DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib`.

## Data Setup

Download the two Kaggle datasets into `data/raw/`:
1. `medihunter/breast-cancer-medical-imaging-colorized-dataset` -> `data/raw/breast_cancer_colorized/`
2. *Medical Imaging (CT-Xray) Colorization New Dataset* (Shuvo Kumar Basak) -> extract `Digitally Reconstructed Radiographs (DRR) - Bones/` into `data/raw/medical_ct_xray_colorization/`

## Running the Experiments

```bash
python scripts/verify_colormaps.py
python scripts/audit_breast_cancer.py
python scripts/prepare_dataset.py
python scripts/run_image_processing_baseline.py
python scripts/run_classical_segmentation.py

python scripts/train_unet.py \
    --modalities grey clahe colour_jet colour_plasma colour_jet_histmatch \
    --seeds 42 123 2026 \
    --epochs 40 \
    --batch-size 16 \
    --lr 1.5e-3 \
    --img-size 256 \
    --base-channels 16

python scripts/run_error_analysis.py
python scripts/plot_breast_cancer_audit.py
```

## Notes on Reproducibility

- Splits in `splits/` are grouped by patient ID (`GroupShuffleSplit`, `random_state=42`) so no patient appears in more than one split.
- All stochastic runs (K-means and U-Net) use seeds `42`, `123`, and `2026`.
- Single-channel inputs (`grey`, `clahe`) are replicated to 3 channels in U-Net so every modality has the same parameter count and initial weights per seed.
- Classical threshold polarity and U-Net checkpoints are selected on `splits/val.csv` only.
