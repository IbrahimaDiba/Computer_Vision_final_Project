from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def inspect_breast_cancer(root: Path) -> None:
    print("=" * 72)
    print("1. BREAST CANCER MEDICAL IMAGING COLORIZED DATASET")
    print("=" * 72)
    files = sorted(root.rglob("*.jpg")) + sorted(root.rglob("*.png"))
    print(f"Total image files: {len(files)}")

    by_split_cls = Counter()
    suffix_counts = Counter()
    shapes = Counter()
    chroma_vals = []

    for f in files:
        parts = f.parts
        by_split_cls[(parts[-3], parts[-2])] += 1
        m = re.search(r"_(\d+)\.(jpg|png)$", f.name)
        if m:
            suffix_counts[int(m.group(1))] += 1

    print("Counts by (split, class):")
    for k, v in sorted(by_split_cls.items()):
        print(f"  {k}: {v}")
    print("Filename suffix distribution (_1 .. _13):", dict(sorted(suffix_counts.items())))

    sample_files = files[:: max(1, len(files) // 200)]
    for f in sample_files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        shapes[img.shape] += 1
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        chroma = np.mean(np.std(rgb, axis=2))
        chroma_vals.append(chroma)

    print("Sample shapes:", dict(shapes))
    print(
        f"Mean per-pixel RGB std (chromaticity): "
        f"min={min(chroma_vals):.2f}, median={np.median(chroma_vals):.2f}, max={max(chroma_vals):.2f}"
    )

    by_suffix = {}
    for f in files:
        m = re.search(r"_(\d+)\.(jpg|png)$", f.name)
        if m:
            s = int(m.group(1))
            if s not in by_suffix:
                by_suffix[s] = f

    keys = sorted(by_suffix.keys())
    ncols = 4
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows))
    axes = np.atleast_2d(axes).ravel()
    for ax, s in zip(axes, keys):
        img = cv2.cvtColor(cv2.imread(str(by_suffix[s])), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(f"Suffix _{s}\n{by_suffix[s].parent.parent.name}/{by_suffix[s].parent.name}", fontsize=9)
        ax.axis("off")
    for ax in axes[len(keys):]:
        ax.axis("off")
    fig.suptitle("Breast Cancer Colorized Dataset — Sample per Suffix", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = Path("results/figures/eda_breast_cancer_samples.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved montage -> {out}")


def inspect_drr_bones(root: Path) -> None:
    print("\n" + "=" * 72)
    print("2. MEDICAL IMAGING (CT-XRAY) COLORIZATION — DRR BONES SUBSET")
    print("=" * 72)
    data_dir = root / "Digitally Reconstructed Radiographs (DRR) - Bones" / "data"
    if not data_dir.exists():
        data_dir = root / "data"

    transforms = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    print(f"Found {len(transforms)} transform folders:")

    transform_info = {}
    for tdir in transforms:
        imgs = sorted(tdir.glob("*.jpg"))
        masks = [p for p in imgs if "_mask_" in p.name]
        scans = [p for p in imgs if "_mask_" not in p.name]
        suffixes = set()
        for p in scans[:5]:
            m = re.search(r"_(\d+)\.jpg$", p.name)
            if m:
                suffixes.add(int(m.group(1)))
        sample = cv2.cvtColor(cv2.imread(str(scans[0])), cv2.COLOR_BGR2RGB)
        chroma = float(np.mean(np.std(sample.astype(np.float32), axis=2)))
        print(
            f"  {tdir.name:<34s} | scans={len(scans):3d} | masks={len(masks):3d} "
            f"| suffix={sorted(suffixes)} | shape={sample.shape} | mean_chroma={chroma:5.2f}"
        )
        transform_info[tdir.name] = (scans, masks, sorted(suffixes)[0] if suffixes else -1)

    first_scan_name = transform_info[transforms[0].name][0][0].name
    base_id = re.sub(r"_\d+\.jpg$", "", first_scan_name)
    print(f"\nVisualizing paired scan & mask for base_id: {base_id}")

    fig, axes = plt.subplots(4, 7, figsize=(20, 11))
    axes = axes.ravel()
    idx = 0
    for tdir in transforms:
        _, _, suf = transform_info[tdir.name]
        scan_p = tdir / f"{base_id}_{suf}.jpg"
        mask_p = tdir / f"{base_id}_mask_{suf}.jpg"
        if scan_p.exists():
            img = cv2.cvtColor(cv2.imread(str(scan_p)), cv2.COLOR_BGR2RGB)
            axes[idx].imshow(img)
            axes[idx].set_title(f"{tdir.name}\n(_{suf}) scan", fontsize=8)
            axes[idx].axis("off")
            idx += 1
        if mask_p.exists():
            msk = cv2.cvtColor(cv2.imread(str(mask_p)), cv2.COLOR_BGR2RGB)
            axes[idx].imshow(msk)
            axes[idx].set_title(f"{tdir.name}\n(_{suf}) mask", fontsize=8)
            axes[idx].axis("off")
            idx += 1
    for ax in axes[idx:]:
        ax.axis("off")

    fig.suptitle(f"DRR Bones: All 13 Transforms (Scan + Mask) — {base_id[:45]}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path("results/figures/eda_drr_13_transforms.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved montage -> {out}")


if __name__ == "__main__":
    inspect_breast_cancer(Path("data/raw/breast_cancer_colorized"))
    inspect_drr_bones(
        Path("data/raw/medical_ct_xray_colorization/Digitally Reconstructed Radiographs (DRR) - Bones")
    )
