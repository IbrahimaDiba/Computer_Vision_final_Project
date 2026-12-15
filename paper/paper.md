# Does Pseudo-Colourisation Help or Hurt Medical Image Segmentation? A Controlled Comparison Against Original Greyscale and CLAHE Enhancement

## Abstract

Pseudo-colourisation of greyscale radiographs and CT scans is often used in public medical imaging datasets to improve visualization or adapt scans to 3-channel neural networks. Whether colourising scalar radiological images actually improves segmentation accuracy remains an open practical question. We run a controlled study using two public Kaggle colourised medical datasets: the *Medical Imaging (CT-Xray) Colorization New Dataset* (DRR Bones subset, $n = 193$ paired chest radiographs and bone masks from 186 patients) and the *Breast Cancer Medical Imaging Colorized Dataset* ($n = 2{,}800$ mammograms). First, we reverse-engineer how the colourisation was generated and find that both datasets apply deterministic 1D OpenCV lookup tables (mainly `COLORMAP_JET`, `COLORMAP_PLASMA`, and `COLORMAP_HOT`), with three separate folders (`Basic_Color_Map`, `3D_Rendering`, `3D_Volume_Rendering`) containing bit-for-bit identical copies of `JET`. Inverting `PLASMA` recovers the original 8-bit greyscale images within $2.52 / 255$ mean RGB distance. Second, in the image-processing baseline, CLAHE increases bone-to-background Contrast-to-Noise Ratio (CNR) by +17.3% ($0.579 \to 0.679$), while `JET` luminance drops CNR by -45.4% ($0.316$) and shifts anatomical contrast into chromatic channels (`Lab_b`, `YCrCb_Cb`, `HSV_H`). Third, across classical per-channel segmentation (Otsu, adaptive thresholding, and K-means) and a controlled U-Net trained across 5 input representations and 3 random seeds (`42, 123, 2026`) on fixed patient-grouped splits, CLAHE-enhanced greyscale achieves the best test performance (Dice $0.8298 \pm 0.0013$, IoU $0.7098 \pm 0.0020$, HD95 $10.24 \pm 0.63\text{ px}$). CLAHE significantly outperforms both original greyscale (Dice $+0.0031$, Wilcoxon $p = 0.0059$; HD95 $-0.98\text{ px}$, $p = 0.00012$) and `JET` pseudo-colourisation (Dice $+0.0027$, Wilcoxon $p = 0.0072$; HD95 $-0.57\text{ px}$, $p = 0.0228$). By contrast, `JET` gives no statistically significant overlap gain over original greyscale (Dice $+0.0005$, Wilcoxon $p = 0.524$), and histogram matching on `JET` luminance significantly hurts segmentation (Dice $-0.0040$, $p = 9.9 \times 10^{-5}$). For radiographic segmentation, local greyscale contrast enhancement via CLAHE is more accurate and safer than 1D pseudo-colourisation.

## 1. Introduction

Radiographs and CT projections record scalar X-ray attenuation. Because human observers distinguish more hues than grey levels, mapping scalar medical images into 3-channel RGB colour (pseudo-colourisation) is sometimes proposed to aid reading or feed 3-channel convolutional networks.

However, non-monotonic rainbow colormaps such as `JET` introduce sharp chromatic transitions at arbitrary intensity levels, creating false contours that do not correspond to real anatomical boundaries (Borkin et al., 2011; Crameri et al., 2020). Furthermore, if colourisation is produced by a deterministic 1D lookup table (LUT), the Data Processing Inequality implies that it cannot add new anatomical mutual information beyond the original greyscale image.

In this paper we test a direct question: for the same medical images, is segmentation more accurate on the original greyscale, on CLAHE-enhanced greyscale, or on the pseudo-colourised version?

We first audit how two public Kaggle medical colourisation datasets were constructed. We then evaluate three preprocessing techniques (colour-space decomposition, CLAHE, and histogram matching), benchmark two classical per-channel segmentation methods (thresholding and K-means) against a controlled U-Net trained across three random seeds on fixed patient-grouped splits, and examine preprocessing ablations and failure cases.

## 2. Related Work

U-Net (Ronneberger et al., 2015) is the standard baseline architecture for 2D medical segmentation, while Otsu thresholding (Otsu, 1979) and K-means clustering provide transparent classical comparisons. In radiography, Contrast Limited Adaptive Histogram Equalization (CLAHE; Pizer et al., 1987; Zuiderveld, 1994) is widely used to enhance local bone and soft-tissue edges while limiting noise amplification.

In medical visualization, Borkin et al. (2011) showed that rainbow (`JET`) colormaps increase diagnostic error rates compared with perceptually ordered scales. Crameri et al. (2020) generalized this critique across scientific domains, showing that non-uniform colormaps distort underlying data gradients. Meanwhile, public Kaggle collections such as the *Medical Imaging (CT-Xray) Colorization New Dataset* (Basak, 2025) and the *Breast Cancer Medical Imaging Colorized Dataset* (Medi Hunter, 2025) apply multi-transform colourisation pipelines to standard radiology benchmarks including LIDC-IDRI (Armato et al., 2011). To our knowledge, no prior controlled study has reverse-engineered their colourisation mechanism and compared original greyscale, CLAHE, and pseudo-colourisation on identical scans with patient-grouped splits and matched model capacity.

## 3. Materials and Methods

### 3.1 Datasets and Colourisation Audit

We examined both datasets:

1. **DRR Bones (`Medical Imaging (CT-Xray) Colorization New Dataset`):** 193 paired chest CT Digitally Reconstructed Radiographs and bone-projection masks ($512 \times 512$) from 186 unique patients (LIDC-IDRI and C3N), stored across 13 transform folders. This serves as the controlled segmentation benchmark.
2. **`Breast Cancer Medical Imaging Colorized Dataset`:** 2,800 colourised mammograms ($640 \times 640$, 1,400 class `0` and 1,400 class `1`) spread across 10 colourisation suffixes (`_1, _2, _3, _4, _7, _8, _9, _10, _11, _12`). Because it contains image-level labels only and no pixel masks, it is used for cross-dataset colourisation auditing.

To determine how the colourisation was created, we projected pixels from each transform folder and suffix onto all 15 built-in OpenCV 256-entry RGB colormaps (`cv2.applyColorMap`) by nearest-neighbour Euclidean distance. In DRR Bones, `Basic_Color_Map` (`_1`), `3D_Rendering` (`_10`), and `3D_Volume_Rendering` (`_12`) are bit-for-bit identical (`max abs diff = 0`) copies of `cv2.COLORMAP_JET` (mean RGB distance $5.66$, due to JPEG compression). `LUT_Color_Map` (`_8`) matches `cv2.COLORMAP_PLASMA` (mean distance $2.49$), and `Heatmap_Visualization` (`_11`) matches `cv2.COLORMAP_HOT` (mean distance $2.06$).

Inverting `PLASMA` and `JET` independently recovers the same 8-bit greyscale radiograph with a cross-colormap mean absolute error of $3.68 / 255$ (1.4% of dynamic range) across all 193 scans (Figure 1). The same OpenCV LUTs explain 9 of the 10 suffixes in the Breast Cancer dataset (Figure 7), where mixing suffixes across images causes empty backgrounds to switch between dark blue (`_1`), dark red (`_4`), and bright yellow (`_8`).

![LUT Inversion Verification](../results/figures/forensic_lut_inversion.png)
*Figure 1: OpenCV LUT inversion recovers the original 8-bit greyscale radiograph and bone projection from `JET` and `PLASMA` with cross-colormap $\text{MAE} = 3.37 / 255$ on this example.*

### 3.2 Controlled Representations and Fixed Patient Splits

Using the recovered 8-bit greyscale images (`grey`) and binarized bone masks ($M_{\text{gray}} \ge 20$, small-object removal $< 32\text{ px}$; detailed in `dataset_card.md`), we created five input versions of the same 193 scans:

1. `grey`: recovered original greyscale radiograph.
2. `clahe`: CLAHE-enhanced greyscale (`clipLimit=2.0`, `tileGridSize=(8,8)`).
3. `colour_jet`: `Basic_Color_Map` (`COLORMAP_JET`).
4. `colour_plasma`: `LUT_Color_Map` (`COLORMAP_PLASMA`, perceptually uniform ablation).
5. `colour_jet_histmatch`: `colour_jet` with its CIELAB $L^*$ luminance histogram matched to `grey`.

Splits were generated at the patient level (`GroupShuffleSplit`, `random_state=42`) so zero patients overlap across splits: Train = 137 images (130 patients, bone ratio $41.1\%$), Validation = 28 images (28 patients, $40.5\%$), and Test = 28 images (28 patients, $40.3\%$).

### 3.3 Segmentation Methods and Evaluation

All segmentation experiments run at $256 \times 256$ resolution:

- **Per-channel thresholding:** Otsu and Adaptive Gaussian thresholding (`blockSize=31, C=5`), followed by $5 \times 5$ elliptical closing/opening and small-component removal ($< 64\text{ px}$). Polarity (`bright` vs. `dark`) is chosen on `splits/val.csv` only.
- **Per-channel and 3D K-means ($k=3$):** OpenCV K-means++ across 3 random seeds (`42, 123, 2026`), with target-cluster polarity selected on `splits/val.csv`.
- **Controlled U-Net:** 4-level U-Net (`base_channels=16`, ~1.94M parameters) with BatchNorm and skip connections. Single-channel `grey` and `clahe` images are replicated to 3 channels so every model has identical parameter count and identical weight initialization per seed. Each modality is trained for 40 epochs (`batch_size=16`, `AdamW`, $\text{lr}=1.5 \times 10^{-3}$, cosine annealing to $10^{-5}$, `0.5 BCE + 0.5 Soft Dice` loss, identical horizontal flip and $\pm 10^\circ$ / $0.95\text{--}1.05\times$ affine augmentations) across 3 seeds (`42, 123, 2026`) on Apple M2 Pro (`mps`), giving 15 runs in total. Best validation-Dice checkpoints are evaluated once on `splits/test.csv`.

We report Dice, IoU, Hausdorff Distance (HD), and 95th-percentile Hausdorff Distance (HD95 in pixels). Pairwise differences across the 28 test images (averaged over the 3 seeds) are tested using paired $t$-tests and two-sided Wilcoxon signed-rank tests.

## 4. Results

### 4.1 Image Processing Baseline and Colour-Space Analysis

Table 1 reports quantitative image quality metrics across all 193 scans (visualized in Figure 2).

| Representation | Entropy (bits) | RMS Contrast | Bone-Bg CNR $\uparrow$ | MI w/ Grey (bits) | SSIM w/ Grey |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Original Greyscale | $7.54 \pm 0.10$ | $54.5$ | $0.579 \pm 0.229$ | $4.60$ | $1.000$ |
| CLAHE (`clip=1.0`) | $7.65 \pm 0.08$ | $55.5$ | $0.631 \pm 0.204$ | $2.28$ | $0.962$ |
| CLAHE (`clip=2.0`) | $7.72 \pm 0.06$ | $57.3$ | **$0.679 \pm 0.188$** | $1.71$ | $0.901$ |
| CLAHE (`clip=4.0`) | $7.79 \pm 0.04$ | $58.3$ | $0.749 \pm 0.170$ | $1.27$ | $0.799$ |
| CLAHE + Hist. Match | $7.36 \pm 0.09$ | $54.5$ | $0.682 \pm 0.190$ | $1.70$ | $0.911$ |
| Colour `JET` (Luminance) | $7.10 \pm 0.16$ | $53.7$ | **$0.316 \pm 0.193$** | $3.06$ | $0.657$ |
| Colour `JET` + Hist. Match | $6.99 \pm 0.10$ | $50.8$ | $0.334 \pm 0.178$ | $2.87$ | $0.555$ |
| Colour `PLASMA` (Luminance) | $7.31 \pm 0.07$ | $44.7$ | $0.580 \pm 0.229$ | $3.65$ | $0.957$ |
| Colour `HOT` (Luminance) | $7.65 \pm 0.07$ | $67.0$ | $0.563 \pm 0.233$ | $3.77$ | $0.948$ |

![Image Processing Before/After Comparison](../results/figures/fig1_preprocessing_before_after.png)
*Figure 2: Before/after comparison and luminance histograms on test scan `drr_002` with ground-truth bone contours (green).*

Decomposing `colour_jet` across `RGB`, `HSV`, `CIELAB`, and `YCrCb` (Figure 3) shows where anatomical contrast moves under `JET`. Luminance channels (`YCrCb_Y`: CNR $0.316$, `Lab_L`: $0.292$, `HSV_V`: $0.210$) and `RGB_G` ($0.188$) lose nearly half of the bone-background contrast because `JET` maps mid-range lung intensities to bright cyan/yellow and high-intensity bone to darker red. Instead, bone contrast shifts into the blue-yellow chromatic axis (`Lab_b`: CNR $0.656$, `YCrCb_Cb`: $0.601$, `HSV_H`: $0.556$). In contrast, `PLASMA` preserves luminance CNR ($0.580$) and structural similarity ($\text{SSIM} = 0.957$).

![Colour-Space Channel Analysis](../results/figures/fig2_colourspace_channels.png)
*Figure 3: Bone-background CNR (left) and mutual information with original greyscale (right) per channel in `JET` ($n = 193$).*

### 4.2 Classical Segmentation Benchmark

Table 2 summarizes test-set results for classical thresholding and K-means across key representations (Figure 4).

| Representation | Otsu Dice | Otsu HD95 (px) | Adaptive Dice | Adaptive HD95 (px) | K-means Dice (3 seeds) | K-means HD95 (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original Greyscale | $0.5576$ | $34.88$ | $0.5881$ | $25.95$ | $0.3942 \pm 0.0010$ | $62.19$ |
| CLAHE (`clip=2.0`) | $0.5770$ | **$25.28$** | $0.5806$ | **$21.13$** | $0.4979 \pm 0.0004$ | **$26.55$** |
| `JET_Lab_b` | **$0.6243$** | $36.76$ | **$0.6030$** | $26.99$ | **$0.6025 \pm 0.0001$** | $26.67$ |
| `JET_YCrCb_Cb` | $0.6141$ | $29.96$ | $0.4771$ | $23.05$ | $0.5155 \pm 0.0007$ | $23.46$ |
| `JET_RGB_R` | $0.5868$ | $28.02$ | $0.5561$ | $22.73$ | $0.5153 \pm 0.0002$ | $28.51$ |
| `JET_Lab_L` | $0.5619$ | $43.40$ | $0.5417$ | $27.13$ | $0.5571 \pm 0.0003$ | $37.10$ |
| `JET_RGB_3D` | - | - | - | - | $0.4595 \pm 0.0048$ | $26.41$ |
| `PLASMA_Lab_L` | $0.5355$ | $30.46$ | $0.5844$ | $29.12$ | $0.3706 \pm 0.0010$ | $69.27$ |

![Classical Segmentation Results](../results/figures/fig3_classical_segmentation.png)
*Figure 4: Classical segmentation Dice scores across greyscale, CLAHE, and pseudo-colour channels on the fixed test set.*

Classical intensity-based methods plateau around 0.58-0.62 Dice because ribs overlap soft tissue (heart, mediastinum, diaphragm) in projection radiographs. CLAHE substantially lowers boundary error (reducing Otsu HD95 by 27.5% and K-means HD95 by 57.3%). `JET_Lab_b` reaches the highest classical Dice ($0.624$) because the blue-to-yellow transition in `JET` acts as a steep non-linear stretch near bone intensities, though with worse outer boundary error (Otsu HD95 $36.76\text{ px}$).

### 4.3 Controlled U-Net Benchmark (3 Seeds)

Table 3 reports test performance across the 3 random seeds (`42, 123, 2026`), and Table 4 shows the paired statistical tests.

| U-Net Input Modality | Test Dice $\uparrow$ | Test IoU $\uparrow$ | Test HD (px) $\downarrow$ | Test HD95 (px) $\downarrow$ | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CLAHE Greyscale (`clahe`) | **$0.8298 \pm 0.0013$** | **$0.7098 \pm 0.0020$** | **$27.49$** | **$10.24 \pm 0.63$** | $0.8229$ | $0.8384$ |
| Pseudo-Colour `PLASMA` | $0.8276 \pm 0.0037$ | $0.7065 \pm 0.0055$ | $28.59$ | $10.75 \pm 0.68$ | $0.8202$ | $0.8367$ |
| Pseudo-Colour `JET` | $0.8271 \pm 0.0014$ | $0.7058 \pm 0.0021$ | $28.91$ | $10.81 \pm 0.67$ | $0.8235$ | $0.8323$ |
| Original Greyscale (`grey`) | $0.8267 \pm 0.0022$ | $0.7051 \pm 0.0032$ | $28.90$ | $11.22 \pm 0.46$ | $0.8211$ | $0.8339$ |
| `JET` + Hist. Matching | $0.8231 \pm 0.0005$ | $0.7001 \pm 0.0007$ | $29.66$ | $12.06 \pm 0.03$ | $0.8170$ | $0.8310$ |

| Paired Comparison (Test Set, $n=28$) | $\Delta$ Dice | Paired $t$ ($p$) | Wilcoxon ($p$) | $\Delta$ HD95 (px) | Wilcoxon HD95 ($p$) | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `clahe` vs. `grey` | **$+0.0031$** | **$0.0037$** | **$0.0059$** | **$-0.98$** | **$0.00012$** | CLAHE significantly better |
| `colour_jet` vs. `grey` | $+0.0005$ | $0.4052$ | $0.5237$ | $-0.41$ | $0.0168$ | No significant Dice/IoU gain |
| `colour_jet` vs. `clahe` | **$-0.0027$** | **$0.0051$** | **$0.0072$** | **$+0.57$** | **$0.0228$** | CLAHE significantly beats JET |
| `colour_plasma` vs. `grey` | $+0.0009$ | $0.0646$ | $0.0558$ | $-0.47$ | $0.0083$ | Marginal HD95 gain only |
| `colour_plasma` vs. `colour_jet` | $+0.0005$ | $0.5265$ | $0.4802$ | $-0.06$ | $0.8554$ | Statistically equivalent |
| `colour_jet_histmatch` vs. `colour_jet` | **$-0.0040$** | **$1.5\times 10^{-5}$** | **$9.9\times 10^{-5}$** | **$+1.25$** | **$3.4\times 10^{-5}$** | Hist. matching on JET hurts |

![Controlled U-Net Comparison and Learning Curves](../results/figures/fig4_unet_comparison_and_curves.png)
*Figure 5: Test Dice (Mean $\pm$ SD across 3 seeds) comparing classical baselines and all five U-Net modalities (left), and validation Dice convergence over 40 epochs (right).*

## 5. Ablation and Error Analysis

### 5.1 Preprocessing Ablation
CLAHE is the only preprocessing step that significantly improves all three metrics (Dice, IoU, and HD95) over both original greyscale and `JET` pseudo-colourisation. Because CLAHE enhances local rib-to-lung gradients without breaking monotonic intensity ordering, the encoder receives cleaner boundary cues.

Neither `JET` ($p = 0.524$) nor perceptually uniform `PLASMA` ($p = 0.056$) produces a statistically significant Dice improvement over raw greyscale. Since a convolutional network can learn non-linear mappings directly from greyscale intensity, applying a fixed 1D RGB LUT adds redundancy rather than new anatomical information.

Histogram matching `colour_jet` luminance to `grey` (`colour_jet_histmatch`) significantly degrades segmentation ($\Delta\text{Dice} = -0.0040$, $\Delta\text{HD95} = +1.25\text{ px}$, $p < 10^{-4}$). Adjusting CIELAB $L^*$ independently of $(a^*, b^*)$ pushes pixels outside the sRGB gamut and distorts the smooth 1D LUT trajectory.

### 5.2 Qualitative Failure Cases
Figure 6 shows TP (green), FP (red), and FN (blue) overlays on four challenging test scans (`drr_030`, `drr_154`, `drr_017`, `drr_016`). On `drr_154`, all models miss faint posterior ribs behind the dense liver and diaphragm dome (blue FN bands), where CLAHE recovers slightly more lower rib structure ($+0.004$ Dice). On `drr_030`, `drr_017`, and `drr_016`, false positives (red) appear along lateral soft-tissue folds and scapular margins. On `drr_017` and `drr_016`, `JET` produces slightly more intercostal false positives than `grey` and `clahe` ($-0.006$ and $-0.004$ Dice) near its cyan-green-yellow hue transitions.

![Qualitative Error Analysis on Challenging Test Cases](../results/figures/fig5_error_analysis_failure_cases.png)
*Figure 6: Error overlays (Green = TP, Red = FP, Blue = FN) on four challenging test radiographs.*

### 5.3 Cross-Dataset Audit: Breast Cancer Colorized Dataset
Inspecting all 2,800 mammograms in the *Breast Cancer Medical Imaging Colorized Dataset* (Figure 7) highlights an additional risk in public colourised datasets: mixing 10 OpenCV LUT transforms randomly across train/validation/test splits causes empty image backgrounds to flip between dark blue (`_1`), dark red (`_4`), and bright yellow (`_8`). Models trained on mixed-LUT collections must waste capacity learning colormap invariance instead of pathology.

![Cross-Dataset Audit on Breast Cancer Dataset](../results/figures/fig6_breast_cancer_forensic_audit.png)
*Figure 7: Audit of the Breast Cancer Medical Imaging Colorized Dataset ($n = 2{,}800$), showing background colour inversions across suffixes and nearest-neighbour distances to 1D OpenCV LUTs.*

## 6. Discussion and Limitations

Our experiments show that 1D pseudo-colourisation (`JET` or `PLASMA`) does not significantly improve U-Net segmentation overlap over original greyscale and performs significantly worse than CLAHE-enhanced greyscale. When medical datasets are distributed in pseudo-colourised form, documenting the colourisation mechanism is essential; if it is an invertible 1D LUT, recovering the original greyscale and applying local contrast enhancement (CLAHE) is a simpler and more reliable pipeline.

Several limitations should be noted:
1. The segmentation benchmark has 193 chest DRR scans (28 unseen test patients) and segments anatomical bone projections rather than focal tumours, because the Breast Cancer Colorized dataset does not include pixel-level lesion masks.
2. Because the Kaggle archives store colourised images as lossy JPEGs, LUT-inverted greyscale images contain small compression residuals (~1.4% MAE), though both greyscale and colourised versions share the same compressed source.
3. Both datasets use deterministic 1D OpenCV LUTs. Generative neural colourisation (GANs or diffusion models) could behave differently and carries a higher risk of hallucinating anatomical detail, which we did not test here.
4. We trained a lightweight 4-level U-Net from scratch (1.94M parameters) to keep capacity and initialization strictly identical across modalities; pretrained 3-channel ImageNet encoders may respond differently to RGB colormaps and should be evaluated in future work.

## 7. Conclusion

Using LUT reverse-engineering, colour-space analysis, classical per-channel baselines, and 15 controlled U-Net runs across three random seeds, we find that CLAHE-enhanced greyscale significantly outperforms both original greyscale and `JET` pseudo-colourisation for radiographic bone segmentation, whereas 1D pseudo-colourisation adds no statistically significant overlap gain over raw greyscale and degrades when paired with luminance histogram matching. All code, fixed patient splits, and documentation are reproducible from `README.md`.

## References
1. Armato, S. G., et al. (2011). The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A completed reference database of lung nodules on CT scans. *Medical Physics*, 38(2), 915-931.
2. Basak, S. K. (2025). *Medical Imaging (CT-Xray) Colorization New Dataset*. Kaggle.
3. Borkin, M. A., et al. (2011). Evaluation of Artery Visualizations for Heart Disease Diagnosis. *IEEE TVCG*, 17(12), 2479-2488.
4. Crameri, F., Shephard, G. E., & Heron, P. J. (2020). The misuse of colour in science communication. *Nature Communications*, 11, 5444.
5. Medi Hunter (2025). *Breast Cancer Medical Imaging Colorized Dataset*. Kaggle.
6. Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. *IEEE Trans. Systems, Man, and Cybernetics*, 9(1), 62-66.
7. Pizer, S. M., et al. (1987). Adaptive Histogram Equalization and Its Variations. *CVGIP*, 39(3), 355-368.
8. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI 2015*, pp. 234-241.
9. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. *Graphics Gems IV*, pp. 474-485.
