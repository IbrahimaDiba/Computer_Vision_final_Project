from __future__ import annotations

from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import setup_publication_style


def main() -> None:
    setup_publication_style()
    root = Path("data/raw/breast_cancer_colorized/Breast Cancer/dataset/test/0")
    lut_df = pd.read_csv("results/tables/breast_cancer_forensic_luts.csv")
    ct_df = pd.read_csv("results/tables/breast_cancer_suffix_by_class.csv", index_col=0)
    ct_df = ct_df[ct_df.index != "All"]

    examples = {}
    for f in sorted(root.glob("*.jpg")):
        m = re.search(r"_(\d+)\.jpg$", f.name)
        if m:
            s = int(m.group(1))
            if s in (1, 4, 8, 11) and s not in examples:
                examples[s] = f

    fig = plt.figure(figsize=(15, 7.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0])

    specs = [
        (1, "Suffix _1 (JET)\nBackground = Dark Blue"),
        (4, "Suffix _4 (Blur + JET)\nBackground = Dark Red!"),
        (8, "Suffix _8 (PLASMA)\nBackground = Bright Yellow!"),
        (11, "Suffix _11 (HOT)\nBackground = Black"),
    ]
    for col, (suf, title) in enumerate(specs):
        ax = fig.add_subplot(gs[0, col])
        rgb = cv2.cvtColor(cv2.imread(str(examples[suf])), cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")

    ax_bar = fig.add_subplot(gs[1, :2])
    suffixes = [int(x) for x in ct_df.index]
    x = np.arange(len(suffixes))
    w = 0.38
    ax_bar.bar(x - w / 2, ct_df["0"].values, width=w, label="Class 0 (n=1,400)", color="#4c72b0", alpha=0.9)
    ax_bar.bar(x + w / 2, ct_df["1"].values, width=w, label="Class 1 (n=1,400)", color="#c44e52", alpha=0.9)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"_{s}" for s in suffixes])
    ax_bar.set_ylabel("Number of Mammograms")
    ax_bar.set_xlabel("Colourisation Transform Suffix")
    ax_bar.set_title("Mixed Colourisation Suffixes Across Classes (n = 2,800)")
    ax_bar.legend()

    ax_lut = fig.add_subplot(gs[1, 2:])
    colors = ["#55a868" if d < 10 else "#dd8452" for d in lut_df["mean_rgb_dist"]]
    ax_lut.bar(np.arange(len(lut_df)), lut_df["mean_rgb_dist"], color=colors, alpha=0.9)
    ax_lut.set_xticks(np.arange(len(lut_df)))
    ax_lut.set_xticklabels([f"_{int(r.suffix)}\n({r.identified_lut})" for _, r in lut_df.iterrows()], fontsize=8)
    ax_lut.set_ylabel("Mean RGB Distance to 1D LUT")
    ax_lut.set_title("Forensic LUT Verification (Low Error = Exact 1D OpenCV Colormap)")
    ax_lut.axhline(10.0, color="gray", linestyle="--", linewidth=1.0, label="JPEG noise threshold (~10)")
    ax_lut.legend()

    fig.suptitle("Cross-Dataset Forensic Audit: Breast Cancer Medical Imaging Colorized Dataset", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = Path("results/figures/fig6_breast_cancer_forensic_audit.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
