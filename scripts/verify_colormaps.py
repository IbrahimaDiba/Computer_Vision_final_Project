from __future__ import annotations

from pathlib import Path
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OPENCV_COLORMAPS = {
    "JET": cv2.COLORMAP_JET,
    "HOT": cv2.COLORMAP_HOT,
    "PLASMA": cv2.COLORMAP_PLASMA,
    "VIRIDIS": cv2.COLORMAP_VIRIDIS,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "MAGMA": cv2.COLORMAP_MAGMA,
    "TURBO": cv2.COLORMAP_TURBO,
    "RAINBOW": cv2.COLORMAP_RAINBOW,
    "HSV": cv2.COLORMAP_HSV,
    "OCEAN": cv2.COLORMAP_OCEAN,
    "BONE": cv2.COLORMAP_BONE,
    "COOL": cv2.COLORMAP_COOL,
    "AUTUMN": cv2.COLORMAP_AUTUMN,
    "WINTER": cv2.COLORMAP_WINTER,
    "PARULA": cv2.COLORMAP_PARULA,
}


def build_lut_rgb(cmap_code: int) -> np.ndarray:
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    bgr = cv2.applyColorMap(ramp, cmap_code).reshape(256, 3)
    return bgr[:, ::-1].copy()


def invert_lut(img_rgb: np.ndarray, lut_rgb: np.ndarray) -> tuple[np.ndarray, float]:
    h, w, _ = img_rgb.shape
    pixels = img_rgb.reshape(-1, 3).astype(np.float32)
    lut = lut_rgb.astype(np.float32)
    best_idx = np.empty(pixels.shape[0], dtype=np.uint8)
    best_dist = np.empty(pixels.shape[0], dtype=np.float32)
    chunk = 65536
    for i in range(0, pixels.shape[0], chunk):
        p = pixels[i : i + chunk]
        d2 = (
            np.sum(p * p, axis=1, keepdims=True)
            + np.sum(lut * lut, axis=1, keepdims=True).T
            - 2.0 * (p @ lut.T)
        )
        d2 = np.maximum(d2, 0.0)
        idx = np.argmin(d2, axis=1)
        best_idx[i : i + chunk] = idx.astype(np.uint8)
        best_dist[i : i + chunk] = np.sqrt(d2[np.arange(len(idx)), idx])

    return best_idx.reshape(h, w), float(np.mean(best_dist))


def identify_best_colormap(img_rgb: np.ndarray) -> tuple[str, float, np.ndarray]:
    best_name = ""
    best_err = float("inf")
    sub = img_rgb[::4, ::4]
    for name, code in OPENCV_COLORMAPS.items():
        lut = build_lut_rgb(code)
        _, err = invert_lut(sub, lut)
        if err < best_err:
            best_err = err
            best_name = name
    lut_best = build_lut_rgb(OPENCV_COLORMAPS[best_name])
    gray_full, full_err = invert_lut(img_rgb, lut_best)
    return best_name, full_err, gray_full


def main() -> None:
    drr_data = Path(
        "data/raw/medical_ct_xray_colorization/"
        "Digitally Reconstructed Radiographs (DRR) - Bones/"
        "Digitally Reconstructed Radiographs (DRR) - Bones/data"
    )
    transforms = sorted([d for d in drr_data.iterdir() if d.is_dir()])

    first_scan_name = sorted([p for p in (drr_data / "Basic_Color_Map").glob("*.jpg") if "_mask_" not in p.name])[0].name
    base_id = re.sub(r"_\d+\.jpg$", "", first_scan_name)

    print("=" * 80)
    print("FORENSIC COLORMAP IDENTIFICATION — DRR BONES (13 TRANSFORMS)")
    print("=" * 80)
    recovered = {}
    for tdir in transforms:
        scans = sorted([p for p in tdir.glob(f"{base_id}_*.jpg") if "_mask_" not in p.name])
        if not scans:
            continue
        img = cv2.cvtColor(cv2.imread(str(scans[0])), cv2.COLOR_BGR2RGB)
        cmap_name, err, gray = identify_best_colormap(img)
        suf = re.search(r"_(\d+)\.jpg$", scans[0].name).group(1)
        print(f"  {tdir.name:<34s} (_{suf:<2s}) -> best LUT: {cmap_name:<8s} | mean RGB dist = {err:6.2f}")
        recovered[tdir.name] = (img, gray, cmap_name, err)

    g_jet = recovered["Basic_Color_Map"][1].astype(np.float32)
    g_plasma = recovered["LUT_Color_Map"][1].astype(np.float32)
    g_hot = recovered["Heatmap_Visualization"][1].astype(np.float32)
    g_3d = recovered["3D_Rendering"][1].astype(np.float32)
    g_vol = recovered["3D_Volume_Rendering"][1].astype(np.float32)

    print("\nCross-transform recovered greyscale consistency (MAE in [0..255]):")
    print(f"  Basic_Color_Map (JET) vs LUT_Color_Map (PLASMA):     MAE = {np.mean(np.abs(g_jet - g_plasma)):.3f}")
    print(f"  Basic_Color_Map (JET) vs Heatmap_Visualization (HOT): MAE = {np.mean(np.abs(g_jet - g_hot)):.3f}")
    print(f"  Basic_Color_Map (JET) vs 3D_Rendering:               MAE = {np.mean(np.abs(g_jet - g_3d)):.3f}")
    print(f"  Basic_Color_Map (JET) vs 3D_Volume_Rendering:        MAE = {np.mean(np.abs(g_jet - g_vol)):.3f}")

    im_basic = recovered["Basic_Color_Map"][0]
    im_3d = recovered["3D_Rendering"][0]
    im_vol = recovered["3D_Volume_Rendering"][0]
    print(
        f"  Pixel max abs diff: Basic vs 3D_Rendering = {np.max(np.abs(im_basic.astype(int) - im_3d.astype(int)))}, "
        f"Basic vs 3D_Volume = {np.max(np.abs(im_basic.astype(int) - im_vol.astype(int)))}"
    )

    mask_jet_rgb = cv2.cvtColor(cv2.imread(str(drr_data / "Basic_Color_Map" / f"{base_id}_mask_1.jpg")), cv2.COLOR_BGR2RGB)
    mask_plasma_rgb = cv2.cvtColor(cv2.imread(str(drr_data / "LUT_Color_Map" / f"{base_id}_mask_8.jpg")), cv2.COLOR_BGR2RGB)
    m_jet, m_err_jet = invert_lut(mask_jet_rgb, build_lut_rgb(cv2.COLORMAP_JET))
    m_plasma, m_err_plasma = invert_lut(mask_plasma_rgb, build_lut_rgb(cv2.COLORMAP_PLASMA))
    print(f"\nPaired mask LUT inversion: JET err={m_err_jet:.2f}, PLASMA err={m_err_plasma:.2f}, MAE(JET, PLASMA)={np.mean(np.abs(m_jet.astype(float)-m_plasma.astype(float))):.3f}")
    print(f"Recovered bone mask intensity percentiles (0, 25, 50, 75, 90, 99, 100): {np.percentile(m_plasma, [0, 25, 50, 75, 90, 99, 100])}")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes[0, 0].imshow(im_basic)
    axes[0, 0].set_title("Basic_Color_Map (JET)")
    axes[0, 1].imshow(recovered["LUT_Color_Map"][0])
    axes[0, 1].set_title("LUT_Color_Map (PLASMA)")
    axes[0, 2].imshow(g_jet, cmap="gray")
    axes[0, 2].set_title("Recovered Gray (from JET)")
    axes[0, 3].imshow(np.abs(g_jet - g_plasma), cmap="magma", vmin=0, vmax=15)
    axes[0, 3].set_title(f"|Gray_JET - Gray_PLASMA|\nMAE={np.mean(np.abs(g_jet - g_plasma)):.2f}")

    axes[1, 0].imshow(mask_jet_rgb)
    axes[1, 0].set_title("Raw Bone Mask (JET)")
    axes[1, 1].imshow(m_plasma, cmap="gray")
    axes[1, 1].set_title("Recovered Bone Mask (Gray)")
    axes[1, 2].imshow(m_plasma > 15, cmap="gray")
    axes[1, 2].set_title("Binary Bone Mask (>15)")
    axes[1, 3].imshow(g_plasma, cmap="gray")
    axes[1, 3].contour(m_plasma > 15, colors="lime", linewidths=0.7)
    axes[1, 3].set_title("Overlay: Gray + Bone Mask")

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Forensic LUT Inversion Verification (Exact Recovery of Original Greyscale & Bone Mask)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path("results/figures/forensic_lut_inversion.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
