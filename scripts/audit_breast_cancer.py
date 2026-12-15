from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd

from scripts.verify_colormaps import identify_best_colormap


def main() -> None:
    root = Path("data/raw/breast_cancer_colorized/Breast Cancer/dataset")
    files = sorted(root.rglob("*.jpg"))
    rows = []
    by_suffix_samples = defaultdict(list)

    for f in files:
        split = f.parent.parent.name
        cls = int(f.parent.name)
        m = re.search(r"_(\d+)\.jpg$", f.name)
        suf = int(m.group(1)) if m else -1
        rows.append({"path": str(f), "split": split, "class": cls, "suffix": suf})
        if len(by_suffix_samples[suf]) < 5:
            by_suffix_samples[suf].append(f)

    df = pd.DataFrame(rows)
    print("Breast Cancer Dataset: Split x Class counts")
    print(pd.crosstab(df["split"], df["class"], margins=True))
    print("\nBreast Cancer Dataset: Suffix x Class counts")
    ct = pd.crosstab(df["suffix"], df["class"], margins=True)
    print(ct)

    print("\nForensic LUT identification per suffix (5 samples each):")
    lut_rows = []
    for suf in sorted(by_suffix_samples.keys()):
        cmaps = Counter()
        errs = []
        for f in by_suffix_samples[suf]:
            rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            cname, err, _ = identify_best_colormap(rgb)
            cmaps[cname] += 1
            errs.append(err)
        top_cmap, cnt = cmaps.most_common(1)[0]
        mean_err = float(np.mean(errs))
        print(f"  Suffix _{suf:<2d} -> top LUT: {top_cmap:<8s} ({cnt}/5) | mean RGB dist = {mean_err:6.2f}")
        lut_rows.append({"suffix": suf, "identified_lut": top_cmap, "mean_rgb_dist": round(mean_err, 3)})

    out_dir = Path("results/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lut_rows).to_csv(out_dir / "breast_cancer_forensic_luts.csv", index=False)
    ct.to_csv(out_dir / "breast_cancer_suffix_by_class.csv")
    print("\nSaved forensic tables to results/tables/")


if __name__ == "__main__":
    main()
