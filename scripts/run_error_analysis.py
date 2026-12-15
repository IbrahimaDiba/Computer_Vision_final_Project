from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import setup_publication_style


DATA_DIR = Path("data/processed/drr_bones")
PREDS_DIR = Path("results/preds")
TABLES_DIR = Path("results/tables")
FIGS_DIR = Path("results/figures")
SEEDS = [42, 123, 2026]
IMG_SIZE = 256


def make_error_overlay(gray_u8: np.ndarray, pred_bin: np.ndarray, gt_bin: np.ndarray) -> np.ndarray:
    base = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32) * 0.55
    tp = np.logical_and(pred_bin, gt_bin)
    fp = np.logical_and(pred_bin, ~gt_bin)
    fn = np.logical_and(~pred_bin, gt_bin)

    base[tp] = base[tp] * 0.4 + np.array([40, 210, 80], dtype=np.float32) * 0.6
    base[fp] = base[fp] * 0.3 + np.array([235, 50, 50], dtype=np.float32) * 0.7
    base[fn] = base[fn] * 0.3 + np.array([50, 120, 245], dtype=np.float32) * 0.7
    return np.clip(base, 0, 255).astype(np.uint8)


def main() -> None:
    setup_publication_style()
    df_unet = pd.read_csv(TABLES_DIR / "unet_results_summary.csv")
    df_pi = pd.read_csv(TABLES_DIR / "unet_per_image_results.csv")
    df_cls = pd.read_csv(TABLES_DIR / "classical_segmentation_results.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.4))

    best_otsu = df_cls[df_cls["method"] == "Threshold_otsu"].sort_values("dice_mean", ascending=False).iloc[0]
    best_km = df_cls[df_cls["method"] == "KMeans_k3"].sort_values("dice_mean", ascending=False).iloc[0]

    pretty_map = {
        "grey": "U-Net\nGrey",
        "clahe": "U-Net\nCLAHE",
        "colour_jet": "U-Net\nJET",
        "colour_plasma": "U-Net\nPLASMA",
        "colour_jet_histmatch": "U-Net\nJET+HM",
    }
    labels = [
        f"Otsu\n({best_otsu['representation']})",
        f"K-means\n({best_km['representation']})",
    ] + [pretty_map.get(m, f"U-Net\n({m})") for m in df_unet["modality"]]
    means = [best_otsu["dice_mean"], best_km["dice_mean"]] + df_unet["test_dice_mean"].tolist()
    stds = [0.0, best_km["dice_std"]] + df_unet["test_dice_std"].tolist()
    colors = ["#8c8c8c", "#a6a6a6", "#4c72b0", "#55a868", "#c44e52", "#8172b3", "#dd8452"][: len(labels)]

    x = np.arange(len(labels))
    bars = ax1.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.92)
    for bar, m_val in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width() / 2, m_val + 0.015, f"{m_val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Test Dice Score (Mean ± SD across 3 seeds)")
    ax1.set_title("Classical vs. Controlled U-Net Segmentation (Fixed Test Set)")

    curve_specs = [
        ("grey", "Original Greyscale", "#4c72b0"),
        ("clahe", "CLAHE-Enhanced Greyscale", "#55a868"),
        ("colour_jet", "Pseudo-Colourised (JET)", "#c44e52"),
        ("colour_plasma", "Pseudo-Colourised (PLASMA)", "#8172b3"),
    ]
    for mod, label, col in curve_specs:
        curves = []
        for s in SEEDS:
            p = TABLES_DIR / f"unet_history_{mod}_seed{s}.csv"
            if p.exists():
                curves.append(pd.read_csv(p)["val_dice"].values)
        if not curves:
            continue
        arr = np.vstack(curves)
        epochs = np.arange(1, arr.shape[1] + 1)
        mean_c = arr.mean(axis=0)
        std_c = arr.std(axis=0)
        ax2.plot(epochs, mean_c, label=label, color=col, linewidth=2.0)
        ax2.fill_between(epochs, mean_c - std_c, mean_c + std_c, color=col, alpha=0.15)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Dice Score")
    ax2.set_title("U-Net Validation Convergence (Mean ± SD, 3 Seeds)")
    ax2.legend(loc="lower right")

    fig.suptitle("Controlled U-Net Comparison & Convergence Across Input Modalities", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig4_unet_comparison_and_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    piv = df_pi.groupby(["sample_id", "modality"])["dice"].mean().unstack("modality").reset_index()
    piv["jet_minus_grey"] = piv["colour_jet"] - piv["grey"]
    piv["clahe_minus_grey"] = piv["clahe"] - piv["grey"]
    piv = piv.sort_values("jet_minus_grey")
    piv.to_csv(TABLES_DIR / "error_analysis_per_image_gaps.csv", index=False)

    worst_overall = piv.sort_values("grey").head(2)["sample_id"].tolist()
    worst_jet_gap = [s for s in piv["sample_id"].tolist() if s not in worst_overall][:2]
    selected = worst_overall + worst_jet_gap

    fig, axes = plt.subplots(len(selected), 4, figsize=(15, 3.6 * len(selected)))
    for row_idx, sid in enumerate(selected):
        gray = cv2.resize(cv2.imread(str(DATA_DIR / "grey" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        gt = cv2.resize(cv2.imread(str(DATA_DIR / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 127

        p_grey = cv2.imread(str(PREDS_DIR / "grey_seed42" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE) > 127
        p_clahe = cv2.imread(str(PREDS_DIR / "clahe_seed42" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE) > 127
        p_jet = cv2.imread(str(PREDS_DIR / "colour_jet_seed42" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE) > 127

        r_vals = piv[piv["sample_id"] == sid].iloc[0]

        axes[row_idx, 0].imshow(gray, cmap="gray")
        axes[row_idx, 0].contour(gt, colors="lime", linewidths=0.7)
        axes[row_idx, 0].set_title(f"{sid} — Ground Truth", fontsize=9.5)

        axes[row_idx, 1].imshow(make_error_overlay(gray, p_grey, gt))
        axes[row_idx, 1].set_title(f"U-Net Grey\nMean Dice={r_vals['grey']:.3f}", fontsize=9.5)

        axes[row_idx, 2].imshow(make_error_overlay(gray, p_clahe, gt))
        axes[row_idx, 2].set_title(f"U-Net CLAHE\nMean Dice={r_vals['clahe']:.3f} ({r_vals['clahe_minus_grey']:+.3f})", fontsize=9.5)

        axes[row_idx, 3].imshow(make_error_overlay(gray, p_jet, gt))
        axes[row_idx, 3].set_title(f"U-Net Colour (JET)\nMean Dice={r_vals['colour_jet']:.3f} ({r_vals['jet_minus_grey']:+.3f})", fontsize=9.5)

        for c in range(4):
            axes[row_idx, c].axis("off")

    fig.suptitle(
        "Qualitative Error Analysis on Challenging Test Cases (Green = TP, Red = FP, Blue = FN)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig5_error_analysis_failure_cases.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved error analysis figures and tables to {FIGS_DIR} and {TABLES_DIR}")


if __name__ == "__main__":
    main()
