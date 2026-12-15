from __future__ import annotations

from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from skimage.morphology import remove_small_objects
from sklearn.model_selection import GroupShuffleSplit

from scripts.verify_colormaps import build_lut_rgb, invert_lut
from src.preprocessing.transforms import apply_clahe, apply_histogram_matching


DRR_DATA = Path(
    "data/raw/medical_ct_xray_colorization/"
    "Digitally Reconstructed Radiographs (DRR) - Bones/"
    "Digitally Reconstructed Radiographs (DRR) - Bones/data"
)
OUT_DIR = Path("data/processed/drr_bones")
SPLITS_DIR = Path("splits")

MASK_THRESHOLD = 20
MASK_MIN_AREA = 32
SPLIT_SEED = 42


def extract_patient_id(base_id: str) -> str:
    m = re.match(r"^(LIDC-IDRI-\d+|C3N-\d+)", base_id)
    if m:
        return m.group(1)
    return base_id.split(".")[0]


def main() -> None:
    modalities = [
        "grey",
        "clahe",
        "colour_jet",
        "colour_plasma",
        "colour_hot",
        "colour_jet_histmatch",
        "clahe_histmatch",
        "masks",
    ]
    for m in modalities:
        (OUT_DIR / m).mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    lut_plasma = build_lut_rgb(cv2.COLORMAP_PLASMA)
    lut_jet = build_lut_rgb(cv2.COLORMAP_JET)

    plasma_dir = DRR_DATA / "LUT_Color_Map"
    jet_dir = DRR_DATA / "Basic_Color_Map"
    hot_dir = DRR_DATA / "Heatmap_Visualization"

    scan_files = sorted([p for p in plasma_dir.glob("*.jpg") if "_mask_" not in p.name])
    print(f"Found {len(scan_files)} DRR Bone scans in {plasma_dir}")

    records = []
    for idx, p_plasma in enumerate(scan_files):
        base_id = re.sub(r"_8\.jpg$", "", p_plasma.name)
        sample_id = f"drr_{idx:03d}"
        patient_id = extract_patient_id(base_id)

        p_mask_plasma = plasma_dir / f"{base_id}_mask_8.jpg"
        p_jet = jet_dir / f"{base_id}_1.jpg"
        p_hot = hot_dir / f"{base_id}_11.jpg"
        if not (p_mask_plasma.exists() and p_jet.exists() and p_hot.exists()):
            print(f"  [WARN] Missing pair for {base_id}, skipping.")
            continue

        rgb_plasma = cv2.cvtColor(cv2.imread(str(p_plasma)), cv2.COLOR_BGR2RGB)
        rgb_jet = cv2.cvtColor(cv2.imread(str(p_jet)), cv2.COLOR_BGR2RGB)
        rgb_hot = cv2.cvtColor(cv2.imread(str(p_hot)), cv2.COLOR_BGR2RGB)
        mask_rgb_plasma = cv2.cvtColor(cv2.imread(str(p_mask_plasma)), cv2.COLOR_BGR2RGB)

        gray_u8, err_plasma = invert_lut(rgb_plasma, lut_plasma)
        gray_from_jet, err_jet = invert_lut(rgb_jet, lut_jet)
        cross_mae = float(np.mean(np.abs(gray_u8.astype(np.float32) - gray_from_jet.astype(np.float32))))

        mask_gray, mask_err = invert_lut(mask_rgb_plasma, lut_plasma)
        mask_bin = mask_gray >= MASK_THRESHOLD
        if mask_bin.any():
            mask_bin = remove_small_objects(mask_bin, min_size=MASK_MIN_AREA)
        mask_u8 = (mask_bin.astype(np.uint8)) * 255
        fg_ratio = float(mask_bin.mean())

        clahe_u8 = apply_clahe(gray_u8, clip_limit=2.0, tile_grid_size=(8, 8))
        jet_hm_rgb = apply_histogram_matching(rgb_jet, gray_u8)
        clahe_hm_u8 = apply_histogram_matching(clahe_u8, gray_u8)

        cv2.imwrite(str(OUT_DIR / "grey" / f"{sample_id}.png"), gray_u8)
        cv2.imwrite(str(OUT_DIR / "clahe" / f"{sample_id}.png"), clahe_u8)
        cv2.imwrite(str(OUT_DIR / "colour_jet" / f"{sample_id}.png"), cv2.cvtColor(rgb_jet, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(OUT_DIR / "colour_plasma" / f"{sample_id}.png"), cv2.cvtColor(rgb_plasma, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(OUT_DIR / "colour_hot" / f"{sample_id}.png"), cv2.cvtColor(rgb_hot, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(OUT_DIR / "colour_jet_histmatch" / f"{sample_id}.png"), cv2.cvtColor(jet_hm_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(OUT_DIR / "clahe_histmatch" / f"{sample_id}.png"), clahe_hm_u8)
        cv2.imwrite(str(OUT_DIR / "masks" / f"{sample_id}.png"), mask_u8)

        records.append(
            {
                "sample_id": sample_id,
                "patient_id": patient_id,
                "source_cohort": "C3N" if patient_id.startswith("C3N") else "LIDC-IDRI",
                "original_base_id": base_id,
                "height": gray_u8.shape[0],
                "width": gray_u8.shape[1],
                "mask_fg_ratio": round(fg_ratio, 5),
                "lut_err_plasma": round(err_plasma, 3),
                "lut_err_jet": round(err_jet, 3),
                "lut_cross_mae": round(cross_mae, 3),
                "mask_lut_err": round(mask_err, 3),
            }
        )

    df = pd.DataFrame(records)
    print(f"Prepared {len(df)} paired samples from {df['patient_id'].nunique()} unique patients.")
    print(
        f"LUT inversion stats: mean_err_plasma={df['lut_err_plasma'].mean():.2f}, "
        f"mean_cross_mae(PLASMA vs JET)={df['lut_cross_mae'].mean():.2f}/255, "
        f"mean_fg_ratio={df['mask_fg_ratio'].mean():.3f}"
    )

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SPLIT_SEED)
    train_idx, temp_idx = next(gss_outer.split(df, groups=df["patient_id"]))

    temp_df = df.iloc[temp_idx].reset_index(drop=True)
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SPLIT_SEED)
    val_rel, test_rel = next(gss_inner.split(temp_df, groups=temp_df["patient_id"]))

    split_labels = np.array(["train"] * len(df), dtype=object)
    split_labels[temp_idx[val_rel]] = "val"
    split_labels[temp_idx[test_rel]] = "test"
    df["split"] = split_labels

    train_p = set(df.loc[df["split"] == "train", "patient_id"])
    val_p = set(df.loc[df["split"] == "val", "patient_id"])
    test_p = set(df.loc[df["split"] == "test", "patient_id"])
    assert len(train_p & val_p) == 0
    assert len(train_p & test_p) == 0
    assert len(val_p & test_p) == 0

    df.to_csv(SPLITS_DIR / "all_samples.csv", index=False)
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp].reset_index(drop=True)
        sub.to_csv(SPLITS_DIR / f"{sp}.csv", index=False)
        print(
            f"  Split {sp:<5s}: {len(sub):3d} images | {sub['patient_id'].nunique():3d} patients "
            f"| mean fg_ratio={sub['mask_fg_ratio'].mean():.3f}"
        )


if __name__ == "__main__":
    main()
