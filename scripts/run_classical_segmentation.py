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

from src.evaluation.metrics import compute_segmentation_metrics
from src.preprocessing.transforms import extract_colour_space_channels
from src.segmentation.classical import (
    segment_kmeans,
    segment_threshold,
    select_best_polarity_on_val,
)
from src.utils import setup_publication_style


DATA_DIR = Path("data/processed/drr_bones")
TABLES_DIR = Path("results/tables")
FIGS_DIR = Path("results/figures")
SEEDS = [42, 123, 2026]
IMG_SIZE = 256


def load_resized_inputs(df: pd.DataFrame) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray]]:
    keys = [
        "Grey",
        "CLAHE",
        "CLAHE_HistMatch",
        "JET_RGB_3D",
        "JET_RGB_R",
        "JET_RGB_G",
        "JET_RGB_B",
        "JET_HSV_H",
        "JET_HSV_S",
        "JET_HSV_V",
        "JET_Lab_L",
        "JET_Lab_a",
        "JET_Lab_b",
        "JET_YCrCb_Y",
        "JET_YCrCb_Cr",
        "JET_YCrCb_Cb",
        "PLASMA_RGB_3D",
        "PLASMA_Lab_L",
        "HOT_RGB_3D",
        "HOT_Lab_L",
        "JET_HistMatch_Lab_L",
    ]
    data: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    masks: list[np.ndarray] = []

    for _, row in df.iterrows():
        sid = row["sample_id"]
        g = cv2.resize(cv2.imread(str(DATA_DIR / "grey" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        c = cv2.resize(cv2.imread(str(DATA_DIR / "clahe" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        chm = cv2.resize(cv2.imread(str(DATA_DIR / "clahe_histmatch" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        jet = cv2.resize(cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_jet" / f"{sid}.png")), cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        plasma = cv2.resize(cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_plasma" / f"{sid}.png")), cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        hot = cv2.resize(cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_hot" / f"{sid}.png")), cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        jet_hm = cv2.resize(cv2.cvtColor(cv2.imread(str(DATA_DIR / "colour_jet_histmatch" / f"{sid}.png")), cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        m = cv2.resize(cv2.imread(str(DATA_DIR / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 127

        jet_ch = extract_colour_space_channels(jet)
        pl_ch = extract_colour_space_channels(plasma)
        hot_ch = extract_colour_space_channels(hot)
        jhm_ch = extract_colour_space_channels(jet_hm)

        data["Grey"].append(g)
        data["CLAHE"].append(c)
        data["CLAHE_HistMatch"].append(chm)
        data["JET_RGB_3D"].append(jet)
        for cname in ("RGB_R", "RGB_G", "RGB_B", "HSV_H", "HSV_S", "HSV_V", "Lab_L", "Lab_a", "Lab_b", "YCrCb_Y", "YCrCb_Cr", "YCrCb_Cb"):
            data[f"JET_{cname}"].append(jet_ch[cname])
        data["PLASMA_RGB_3D"].append(plasma)
        data["PLASMA_Lab_L"].append(pl_ch["Lab_L"])
        data["HOT_RGB_3D"].append(hot)
        data["HOT_Lab_L"].append(hot_ch["Lab_L"])
        data["JET_HistMatch_Lab_L"].append(jhm_ch["Lab_L"])
        masks.append(m)

    return data, masks


def main() -> None:
    setup_publication_style()
    val_df = pd.read_csv("splits/val.csv")
    test_df = pd.read_csv("splits/test.csv")

    print(f"Loading val ({len(val_df)}) and test ({len(test_df)}) sets at {IMG_SIZE}x{IMG_SIZE}...")
    val_data, val_masks = load_resized_inputs(val_df)
    test_data, test_masks = load_resized_inputs(test_df)

    summary_rows = []
    per_image_rows = []

    for rep_name in val_data.keys():
        is_3d = val_data[rep_name][0].ndim == 3

        if not is_3d:
            for th_method in ("otsu", "adaptive"):
                pol, val_dice = select_best_polarity_on_val(val_data[rep_name], val_masks, method=th_method)  # type: ignore[arg-type]
                metrics_list = []
                for sid, img, gt in zip(test_df["sample_id"], test_data[rep_name], test_masks):
                    pred = segment_threshold(img, method=th_method, polarity=pol)  # type: ignore[arg-type]
                    m = compute_segmentation_metrics(pred, gt)
                    metrics_list.append(m)
                    per_image_rows.append({"method": f"Threshold_{th_method}", "representation": rep_name, "seed": 42, "sample_id": sid, **m})
                df_m = pd.DataFrame(metrics_list)
                summary_rows.append(
                    {
                        "method": f"Threshold_{th_method}",
                        "representation": rep_name,
                        "val_polarity": pol,
                        "val_dice": round(val_dice, 4),
                        "dice_mean": round(df_m["dice"].mean(), 4),
                        "dice_std": round(df_m["dice"].std(), 4),
                        "iou_mean": round(df_m["iou"].mean(), 4),
                        "iou_std": round(df_m["iou"].std(), 4),
                        "hd_mean": round(df_m["hd"].mean(), 2),
                        "hd95_mean": round(df_m["hd95"].mean(), 2),
                        "hd95_std": round(df_m["hd95"].std(), 2),
                    }
                )

        pol_km, val_dice_km = select_best_polarity_on_val(val_data[rep_name], val_masks, method="kmeans", seed=SEEDS[0])
        seed_dices, seed_ious, seed_hds, seed_hd95s = [], [], [], []
        for seed in SEEDS:
            m_list = []
            for sid, img, gt in zip(test_df["sample_id"], test_data[rep_name], test_masks):
                pred = segment_kmeans(img, k=3, target_cluster=pol_km, seed=seed)  # type: ignore[arg-type]
                m = compute_segmentation_metrics(pred, gt)
                m_list.append(m)
                per_image_rows.append({"method": "KMeans_k3", "representation": rep_name, "seed": seed, "sample_id": sid, **m})
            df_s = pd.DataFrame(m_list)
            seed_dices.append(df_s["dice"].mean())
            seed_ious.append(df_s["iou"].mean())
            seed_hds.append(df_s["hd"].mean())
            seed_hd95s.append(df_s["hd95"].mean())

        summary_rows.append(
            {
                "method": "KMeans_k3",
                "representation": rep_name,
                "val_polarity": pol_km,
                "val_dice": round(val_dice_km, 4),
                "dice_mean": round(float(np.mean(seed_dices)), 4),
                "dice_std": round(float(np.std(seed_dices, ddof=1)), 4),
                "iou_mean": round(float(np.mean(seed_ious)), 4),
                "iou_std": round(float(np.std(seed_ious, ddof=1)), 4),
                "hd_mean": round(float(np.mean(seed_hds)), 2),
                "hd95_mean": round(float(np.mean(seed_hd95s)), 2),
                "hd95_std": round(float(np.std(seed_hd95s, ddof=1)), 2),
            }
        )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(TABLES_DIR / "classical_segmentation_results.csv", index=False)
    pd.DataFrame(per_image_rows).to_csv(TABLES_DIR / "classical_per_image_results.csv", index=False)

    print("\n--- Classical Segmentation Summary (Test Set, sorted by Dice per method) ---")
    for meth in ("Threshold_otsu", "Threshold_adaptive", "KMeans_k3"):
        sub = df_sum[df_sum["method"] == meth].sort_values("dice_mean", ascending=False)
        print(f"\n[{meth}] Top 8 representations:")
        for _, r in sub.head(8).iterrows():
            print(
                f"  {r['representation']:<22s} | Dice={r['dice_mean']:.4f} | IoU={r['iou_mean']:.4f} "
                f"| HD95={r['hd95_mean']:5.2f} px | pol={r['val_polarity']}"
            )

    key_reps = ["Grey", "CLAHE", "JET_RGB_R", "JET_RGB_G", "JET_RGB_B", "JET_HSV_H", "JET_Lab_L", "JET_Lab_a", "JET_Lab_b", "PLASMA_Lab_L", "HOT_Lab_L", "JET_HistMatch_Lab_L"]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    x = np.arange(len(key_reps))
    w = 0.26
    for i, (meth, label, col) in enumerate([
        ("Threshold_otsu", "Otsu Thresholding", "#4c72b0"),
        ("Threshold_adaptive", "Adaptive Thresholding", "#55a868"),
        ("KMeans_k3", "K-means (k=3)", "#c44e52"),
    ]):
        vals = [df_sum.loc[(df_sum["method"] == meth) & (df_sum["representation"] == r), "dice_mean"].values[0] for r in key_reps]
        ax.bar(x + (i - 1) * w, vals, width=w, label=label, color=col, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(key_reps, rotation=35, ha="right")
    ax.set_ylabel("Test Dice Score (higher = better)")
    ax.set_ylim(0, 1.0)
    ax.set_title("Classical Segmentation Performance Across Greyscale, CLAHE, and Pseudo-Colour Channels")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig3_classical_segmentation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved classical results to {TABLES_DIR} and {FIGS_DIR}")


if __name__ == "__main__":
    main()
