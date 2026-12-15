# Research Proposal and Literature Review

## Title
Does Pseudo-Colourisation Help or Hurt Medical Image Segmentation? A Controlled Comparison Against Original Greyscale and CLAHE Enhancement

## 1. Research Question and Hypotheses

Radiographs and CT projections are single-channel scalar images representing X-ray attenuation. Despite this, pseudo-colourised medical datasets are frequently shared on public benchmarks under the assumption that 3-channel RGB colour improves visual inspection or deep learning performance.

**Research question:** For the same medical radiographs, is anatomical segmentation more accurate on the original greyscale image, on a CLAHE-enhanced greyscale image, or on the pseudo-colourised version? In addition, how was the colourisation in public medical colourisation datasets generated, which colour-space channels carry anatomical contrast, and does histogram matching change segmentation accuracy?

We test three hypotheses:

1. **H1 (LUT determinism and information content):** Public Kaggle medical colourisation datasets rely on deterministic 1D lookup tables (OpenCV `COLORMAP_JET`, `COLORMAP_PLASMA`, `COLORMAP_HOT`) rather than generative models. By the Data Processing Inequality ($I(f(X); Y) \le I(X; Y)$), a point-wise 1D LUT cannot add new anatomical mutual information beyond the original scalar intensity, while non-monotonic rainbow colormaps like Jet introduce artificial hue transitions and degrade luminance ordering.
2. **H2 (Channel redistribution and classical segmentation):** In Jet-colourised radiographs, luminance channels (`Lab_L`, `YCrCb_Y`, `HSV_V`) lose bone-to-background contrast because Jet maps mid-range lung intensities to bright cyan/yellow and high-density bone to darker red, pushing contrast into chromatic channels (`Lab_b`, `YCrCb_Cb`, `HSV_H`). Classical per-channel thresholding and K-means will therefore depend strongly on channel choice, whereas CLAHE should improve boundary accuracy.
3. **H3 (Controlled U-Net comparison):** Under identical architecture, parameter count, initialization, augmentations, and training settings across three random seeds, a U-Net trained on CLAHE-enhanced greyscale will match or outperform a U-Net trained on Jet pseudo-colourisation in Dice, IoU, and HD95, while Jet will show no significant overlap advantage over original greyscale.

## 2. Literature Review

### 2.1 Medical Image Segmentation and Contrast Enhancement
Thresholding methods such as Otsu's variance-maximizing algorithm (Otsu, 1979) and K-means intensity clustering remain standard classical baselines for medical image segmentation, while encoder-decoder networks led by U-Net (Ronneberger et al., 2015) dominate supervised segmentation. In radiography, local contrast is often improved using Contrast Limited Adaptive Histogram Equalization (CLAHE; Pizer et al., 1987; Zuiderveld, 1994), which equalizes local tile histograms while clipping contrast amplification to limit noise. Unlike non-monotonic colormaps, CLAHE preserves local intensity ordering.

### 2.2 Pseudo-Colourisation in Radiology
In visualization research, Borkin et al. (2011) showed in a clinical study of arterial visualizations that rainbow (Jet) colormaps significantly increase diagnostic error rates compared to perceptually ordered scales, because abrupt hue shifts create visual boundaries where the underlying data varies smoothly. Crameri et al. (2020) documented the same issue across scientific fields, arguing that non-uniform colormaps distort data gradients and should be replaced by perceptually uniform palettes.

Separately, deep learning work on natural image colourisation (e.g., Zhang et al., 2016) uses neural networks to hallucinate plausible chrominance from greyscale context. In medical imaging, hallucinated colour carries a clinical risk of inventing structures. More recently, public Kaggle datasets such as the *Medical Imaging (CT-Xray) Colorization New Dataset* (Basak, 2025) and the *Breast Cancer Medical Imaging Colorized Dataset* (Medi Hunter, 2025) have released large collections of colourised CT, X-ray, and mammography images (including scans derived from LIDC-IDRI; Armato et al., 2011) for machine learning experiments.

### 2.3 Gap in Prior Work
Although colourised radiology datasets are widely downloaded, prior work rarely checks how the colourisation was actually produced or compares it fairly against greyscale baselines. Specifically, existing work lacks a controlled study that:
- mathematically verifies whether public medical colourisation datasets use 1D LUTs or generative synthesis;
- evaluates original greyscale, CLAHE, and pseudo-colourised versions of the exact same scans under patient-grouped splits, identical U-Net capacity and initialization, and multiple random seeds;
- combines colour-space channel analysis, classical per-channel baselines, deep segmentation, preprocessing ablations (perceptually uniform Plasma and histogram matching), and paired statistical testing on both overlap (Dice, IoU) and boundary (Hausdorff) metrics.

## 3. Experimental Plan

- **Datasets:** 193 paired chest DRR scans and bone masks (186 patients) from the DRR Bones subset of *Medical Imaging (CT-Xray) Colorization New Dataset* for controlled segmentation, plus 2,800 mammograms from *Breast Cancer Medical Imaging Colorized Dataset* for cross-dataset LUT auditing.
- **Image processing baseline:** Colour-space analysis (`RGB`, `HSV`, `CIELAB`, `YCrCb`), CLAHE (`clipLimit` in `{1.0, 2.0, 4.0}`), and histogram matching between versions, evaluated with Shannon entropy, RMS contrast, bone-to-background CNR, mutual information, and SSIM.
- **Segmentation methods:** Per-channel Otsu and adaptive thresholding, per-channel and 3D K-means ($k=3$, 3 seeds), and a 4-level U-Net (`base_channels=16`, 3-channel input parity, 40 epochs, `AdamW`, BCE + Soft Dice loss) trained across five modalities (`grey`, `clahe`, `colour_jet`, `colour_plasma`, `colour_jet_histmatch`) and three seeds (`42`, `123`, `2026`).
- **Evaluation:** Fixed patient-grouped splits (`137 / 28 / 28`), Dice, IoU, HD, and HD95, with paired $t$-tests and two-sided Wilcoxon signed-rank tests.

## 4. References

1. Armato, S. G., et al. (2011). The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A completed reference database of lung nodules on CT scans. *Medical Physics*, 38(2), 915-931.
2. Basak, S. K. (2025). *Medical Imaging (CT-Xray) Colorization New Dataset*. Kaggle.
3. Borkin, M. A., et al. (2011). Evaluation of Artery Visualizations for Heart Disease Diagnosis. *IEEE Transactions on Visualization and Computer Graphics*, 17(12), 2479-2488.
4. Crameri, F., Shephard, G. E., & Heron, P. J. (2020). The misuse of colour in science communication. *Nature Communications*, 11, 5444.
5. Medi Hunter (2025). *Breast Cancer Medical Imaging Colorized Dataset*. Kaggle.
6. Otsu, N. (1979). A Threshold Selection Method from Gray-Level Histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62-66.
7. Pizer, S. M., et al. (1987). Adaptive Histogram Equalization and Its Variations. *Computer Vision, Graphics, and Image Processing*, 39(3), 355-368.
8. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI 2015*, LNCS 9351, pp. 234-241.
9. Zhang, R., Isola, P., & Efros, A. A. (2016). Colorful Image Colorization. *ECCV 2016*, LNCS 9907, pp. 649-666.
10. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. *Graphics Gems IV*, Academic Press, pp. 474-485.
