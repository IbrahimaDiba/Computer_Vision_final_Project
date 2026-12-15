# Dataset Card

## 1. Sources

This project uses two public Kaggle datasets:

1. **Medical Imaging (CT-Xray) Colorization New Dataset** (Shuvo Kumar Basak, Kaggle, 2025). We use the *Digitally Reconstructed Radiographs (DRR) - Bones* subset, which contains 193 paired chest radiographs and bone projection masks (`512x512`) from 186 unique patients. According to `source.txt` in the archive, these originate from `raddar/digitally-reconstructed-radiographs-drr-bones` (built from TCIA LIDC-IDRI and C3N chest CT scans).
2. **Breast Cancer Medical Imaging Colorized Dataset** (Medi Hunter, Kaggle, 2025). Contains 2,800 colourised mammograms (`640x640`, 1,400 class `0` and 1,400 class `1`, derived from `hayder17/breast-cancer-detection`). Because this dataset only provides image-level class labels and no pixel masks, it is used for the cross-dataset colourisation audit rather than segmentation training.

## 2. How the Colourisation Was Generated

To verify whether the colourised images were created by deterministic lookup tables (LUTs) or a generative model, we compared pixels from every transform folder in DRR Bones (and every filename suffix `_1` to `_12` in Breast Cancer) against all 15 OpenCV built-in colormaps (`cv2.applyColorMap`) using nearest-neighbour Euclidean distance in RGB space.

| Folder (DRR Bones) | Suffix | Closest OpenCV LUT | Mean RGB Dist. | Notes |
| :--- | :---: | :--- | :---: | :--- |
| `Basic_Color_Map` | `_1` | `COLORMAP_JET` | 5.66 | Non-monotonic rainbow LUT |
| `Adaptive_Histogram_Equalization` | `_2` | CLAHE + `JET` | 6.26 | Local equalization then Jet |
| `Contrast_Stretching` | `_3` | Stretch + `JET` | 5.66 | Linear stretch then Jet |
| `Gaussian_Blur` | `_4` | Blur + `JET` | 5.53 | Blurred then Jet |
| `Edge_Detection` | `_5` | Canny edges | 0.00 | Mostly black on soft DRRs |
| `Random_Color_Palette` | `_6` | Random 256 LUT | 36.64 | High-frequency colour noise |
| `Gamma_Correction` | `_7` | Gamma + `JET` | 5.30 | Gamma curve then Jet |
| `LUT_Color_Map` | `_8` | `COLORMAP_PLASMA` | 2.49 | Monotonic perceptually uniform LUT |
| `Alpha_Blending` | `_9` | Grey + `JET` blend | 61.98 | Desaturated overlay |
| `3D_Rendering` | `_10` | `COLORMAP_JET` | 5.66 | Identical to `_1` (max pixel diff = 0) |
| `Heatmap_Visualization` | `_11` | `COLORMAP_HOT` | 2.06 | Monotonic black-red-yellow-white LUT |
| `3D_Volume_Rendering` | `_12` | `COLORMAP_JET` | 5.66 | Identical to `_1` (max pixel diff = 0) |
| `Interactive_Segmentation` | `_13` | Otsu mask + `PLASMA` | 6.05 | Thresholded lung/body silhouette |

Both datasets apply 1D OpenCV colormaps followed by JPEG compression. Because `COLORMAP_PLASMA` and `COLORMAP_JET` are 1D curves in RGB space, inverting `PLASMA` recovers the original 8-bit greyscale image with a mean RGB projection distance of 2.52/255. Comparing the greyscale recovered from `PLASMA` against the greyscale recovered from `JET` gives a mean absolute difference of 3.68/255 across all 193 scans (consistent with JPEG 4:2:0 compression).

In the Breast Cancer dataset, 10 of these suffixes (`_1, _2, _3, _4, _7, _8, _9, _10, _11, _12`) are mixed across train, validation, and test folders. Because some transforms invert or shift low intensities, the empty background flips between dark blue (`_1`), dark red (`_4`), and bright yellow (`_8`).

## 3. Binary Bone Mask Derivation

Each DRR Bones scan (`<base_id>_<suf>.jpg`) is paired with a bone projection image (`<base_id>_mask_<suf>.jpg`) that was also colourised by the same script. We constructed binary masks for segmentation in `scripts/prepare_dataset.py` as follows:

1. Invert `LUT_Color_Map/<base_id>_mask_8.jpg` through `cv2.COLORMAP_PLASMA` (which has the lowest LUT inversion error) to obtain the continuous bone projection $M_{\text{gray}} \in [0, 255]$.
2. Binarise at threshold $M_{\text{gray}} \ge 20$ to separate ribs, spine, and clavicles from background compression noise.
3. Remove isolated components smaller than 32 pixels using `skimage.morphology.remove_small_objects`.
4. Save masks losslessly as 8-bit PNGs (`0` and `255`).

Across all 193 masks (`512x512`, resized with nearest-neighbour interpolation to `256x256` during experiments), the mean foreground bone area is 40.9%.

## 4. Splits

Several C3N patients appear multiple times with different CT reconstructions. To avoid patient leakage, splits were created with `GroupShuffleSplit` (`random_state=42`) grouped by patient ID (`LIDC-IDRI-XXXX` or `C3N-XXXXX`) and saved in `splits/`:

| Split | File | Images | Unique Patients | Mean Bone Ratio |
| :--- | :--- | :---: | :---: | :---: |
| Train | `splits/train.csv` | 137 | 130 | 0.411 |
| Validation | `splits/val.csv` | 28 | 28 | 0.405 |
| Test | `splits/test.csv` | 28 | 28 | 0.403 |
| Total | `splits/all_samples.csv` | 193 | 186 | 0.409 |

## 5. Licensing and Limitations

The underlying CT volumes come from TCIA LIDC-IDRI and CPTAC/C3N (CC BY 3.0; Armato et al., 2011). Before any external submission, the Kaggle dataset license terms on both pages should be checked and both the Kaggle releases and original TCIA sources cited.

Main limitations of the derived data:
- Recovered greyscale images retain small JPEG compression residuals (~1.4% MAE) from the source archives.
- The binary bone masks are thresholded from continuous DRR bone projections rather than manual radiologist outlines, so very faint rib edges near the threshold have some ambiguity.
- The Breast Cancer Colorized dataset has no pixel-level masks, limiting segmentation benchmarking to the 193 DRR Bones pairs.
