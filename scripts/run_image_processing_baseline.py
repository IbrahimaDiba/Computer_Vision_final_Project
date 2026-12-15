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

from src.preprocessing.transforms import (
    apply_clahe,
    compute_image_quality_metrics,
    extract_colour_space_channels,
    test_deterministic_lut_colourisation,
)
from src.utils import setup_publication_style


DATA_DIR = Path("data/processed/drr_bones")
TABLES_DIR = Path("results/tables")
FIGS_DIR = Path("results/figures")


def main() -> None:
    setup_publication_style()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv("splits/all_samples.csv")
    print(f"Running image processing baseline on {len(df_all)} images...")

    preproc_rows = []
    channel_rows = []
    lut_forensics = []

    for _, row in df_all.iterrows():
        sid = row["sample_id"]
        gray = cv2.imread(str(DATA_DIR / "grey" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        clahe = cv2.imread(str(DATA_DIR / "clahe" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        clahe_hm = cv2.imread(str(DATA_DIR / "clahe_histmatch" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        jet = cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_jet" / f"{sid}.png")), cv2.COLOR_BGR2RGB)
        plasma = cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_plasma" / f"{sid}.png")), cv2.COLOR_BGR2RGB)
        hot = cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_hot" / f"{sid}.png")), cv2.COLOR_BGR2GRAY)
        jet_hm = cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_jet_histmatch" / f"{sid}.png")), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(DATA_DIR / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE) > 127

        clahe_1 = apply_clahe(gray, clip_limit=1.0, tile_grid_size=(8, 8))
        clahe_4 = apply_clahe(gray, clip_limit=4.0, tile_grid_size=(8, 8))

        variants = {
            "Original_Grey": gray,
            "CLAHE_clip1.0": clahe_1,
            "CLAHE_clip2.0": clahe,
            "CLAHE_clip4.0": clahe_4,
            "CLAHE_HistMatch": clahe_hm,
            "Colour_JET_Lum": cv2.cvtColor(jet, cv2.COLOR_RGB2GRAY),
            "Colour_JET_HistMatch_Lum": cv2.cvtColor(jet_hm, cv2.COLOR_RGB2GRAY),
            "Colour_PLASMA_Lum": cv2.cvtColor(plasma, cv2.COLOR_RGB2GRAY),
            "Colour_HOT_Lum": hot,
        }
        for vname, v_img in variants.items():
            m = compute_image_quality_metrics(v_img, gray, mask)
            m["variant"] = vname
            m["sample_id"] = sid
            preproc_rows.append(m)

        channels = extract_colour_space_channels(jet)
        for ch_name, ch_img in channels.items():
            m = compute_image_quality_metrics(ch_img, gray, mask)
            m["channel"] = ch_name
            m["sample_id"] = sid
            channel_rows.append(m)

        if int(sid.split("_")[1]) % 5 == 0:
            f_jet = test_deterministic_lut_colourisation(gray, jet)
            f_jet["colormap"] = "JET"
            f_jet["sample_id"] = sid
            lut_forensics.append(f_jet)
            f_pl = test_deterministic_lut_colourisation(gray, plasma)
            f_pl["colormap"] = "PLASMA"
            f_pl["sample_id"] = sid
            lut_forensics.append(f_pl)

    df_pre = pd.DataFrame(preproc_rows)
    pre_summary = (
        df_pre.groupby("variant", sort=False)[["entropy", "rms_contrast", "cnr_lesion_bg", "mi_with_gray", "ssim_with_gray"]]
        .agg(["mean", "std"])
    )
    pre_summary.columns = [f"{a}_{b}" for a, b in pre_summary.columns]
    pre_summary = pre_summary.reset_index()
    pre_summary.to_csv(TABLES_DIR / "preprocessing_summary.csv", index=False)

    df_ch = pd.DataFrame(channel_rows)
    ch_summary = (
        df_ch.groupby("channel", sort=False)[["entropy", "rms_contrast", "cnr_lesion_bg", "mi_with_gray", "ssim_with_gray"]]
        .agg(["mean", "std"])
    )
    ch_summary.columns = [f"{a}_{b}" for a, b in ch_summary.columns]
    ch_summary = ch_summary.reset_index()
    ch_summary.to_csv(TABLES_DIR / "colourspace_channel_analysis.csv", index=False)

    df_lut = pd.DataFrame(lut_forensics)
    lut_summary = df_lut.groupby("colormap")[["mean_cond_std", "mean_chroma", "max_chroma"]].agg(["mean", "std"])
    lut_summary.columns = [f"{a}_{b}" for a, b in lut_summary.columns]
    lut_summary.reset_index().to_csv(TABLES_DIR / "forensic_lut_determinism.csv", index=False)

    print("\n--- Preprocessing Quantitative Summary (Mean +/- SD) ---")
    for _, r in pre_summary.iterrows():
        print(
            f"  {r['variant']:<25s} | Ent={r['entropy_mean']:.2f}±{r['entropy_std']:.2f} "
            f"| RMS={r['rms_contrast_mean']:5.1f} | CNR={r['cnr_lesion_bg_mean']:.3f}±{r['cnr_lesion_bg_std']:.3f} "
            f"| MI={r['mi_with_gray_mean']:.2f} | SSIM={r['ssim_with_gray_mean']:.3f}"
        )

    print("\n--- Colour-Space Channel Analysis on Colour_JET (Mean) ---")
    for _, r in ch_summary.iterrows():
        print(
            f"  {r['channel']:<10s} | Ent={r['entropy_mean']:.2f} | RMS={r['rms_contrast_mean']:5.1f} "
            f"| CNR={r['cnr_lesion_bg_mean']:.3f} | MI={r['mi_with_gray_mean']:.2f} | SSIM={r['ssim_with_gray_mean']:+.3f}"
        )

    test_df = pd.read_csv("splits/test.csv")
    ex_sid = test_df.iloc[0]["sample_id"]
    gray = cv2.imread(str(DATA_DIR / "grey" / f"{ex_sid}.png"), cv2.IMREAD_GRAYSCALE)
    clahe = cv2.imread(str(DATA_DIR / "clahe" / f"{ex_sid}.png"), cv2.IMREAD_GRAYSCALE)
    jet = cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_jet" / f"{ex_sid}.png")), cv2.COLOR_BGR2RGB)
    plasma = cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_plasma" / f"{ex_sid}.png")), cv2.COLOR_BGR2RGB)
    jet_hm = cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_jet_histmatch" / f"{ex_sid}.png")), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(DATA_DIR / "masks" / f"{ex_sid}.png"), cv2.IMREAD_GRAYSCALE) > 127

    fig, axes = plt.subplots(2, 5, figsize=(18, 7.2), gridspec_kw={"height_ratios": [1.5, 1.0]})
    panels = [
        ("Original Greyscale", gray, True),
        ("CLAHE (clip=2.0)", clahe, True),
        ("Colourised (JET)", jet, False),
        ("Colourised (PLASMA)", plasma, False),
        ("JET + Hist. Matched", jet_hm, False),
    ]
    for col, (title, im, is_gray) in enumerate(panels):
        ax_im = axes[0, col]
        if is_gray:
            ax_im.imshow(im, cmap="gray", vmin=0, vmax=255)
            lum = im
        else:
            ax_im.imshow(im)
            lum = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        ax_im.contour(mask, colors="lime", linewidths=0.5, alpha=0.8)
        m = compute_image_quality_metrics(lum, gray, mask)
        ax_im.set_title(f"{title}\nCNR={m['cnr_lesion_bg']:.2f} | Ent={m['entropy']:.2f}", fontsize=10)
        ax_im.axis("off")

        ax_h = axes[1, col]
        ax_h.hist(lum.ravel(), bins=64, range=(0, 255), color="#2b5c8f" if is_gray else "#c44e52", alpha=0.8, density=True)
        ax_h.set_xlim(0, 255)
        ax_h.set_xlabel("Luminance Intensity")
        if col == 0:
            ax_h.set_ylabel("Density")
        ax_h.set_title(f"SSIM={m['ssim_with_gray']:.2f} | MI={m['mi_with_gray']:.2f}", fontsize=9)

    fig.suptitle(f"Image Processing Baseline: Before/After Visual & Histogram Comparison ({ex_sid})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig1_preprocessing_before_after.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    ch_plot = ch_summary.copy()
    x = np.arange(len(ch_plot))

    colors = ["#4c72b0" if c == "Gray" else ("#dd8452" if c.startswith("RGB") else ("#55a868" if c.startswith("HSV") else ("#c44e52" if c.startswith("Lab") else "#8172b3"))) for c in ch_plot["channel"]]
    ax1.bar(x, ch_plot["cnr_lesion_bg_mean"], yerr=ch_plot["cnr_lesion_bg_std"], color=colors, capsize=3, alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ch_plot["channel"], rotation=45, ha="right")
    ax1.set_ylabel("Bone–Background CNR (higher = better separation)")
    ax1.set_title("Anatomical Contrast-to-Noise Ratio per Channel (JET)")

    ax2.bar(x, ch_plot["mi_with_gray_mean"], yerr=ch_plot["mi_with_gray_std"], color=colors, capsize=3, alpha=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ch_plot["channel"], rotation=45, ha="right")
    ax2.set_ylabel("Mutual Information with Original Greyscale (bits)")
    ax2.set_title("Information Preserved per Channel (JET)")

    fig.suptitle("Colour-Space Analysis of Pseudo-Colourised Radiographs (n = 193)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig2_colourspace_channels.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figures to {FIGS_DIR} and tables to {TABLES_DIR}")


if __name__ == "__main__":
    main()
