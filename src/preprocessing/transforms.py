from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from skimage.exposure import match_histograms
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def to_grayscale_u8(img_rgb: np.ndarray) -> np.ndarray:
    if img_rgb.ndim == 2:
        return img_rgb.astype(np.uint8)
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)


def apply_clahe(
    gray_u8: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    return clahe.apply(gray_u8)


def apply_histogram_matching(source_u8: np.ndarray, reference_u8: np.ndarray) -> np.ndarray:
    if source_u8.ndim == 3 and reference_u8.ndim == 2:
        lab = cv2.cvtColor(source_u8, cv2.COLOR_RGB2LAB)
        matched_l = match_histograms(lab[:, :, 0], reference_u8, channel_axis=None)
        lab[:, :, 0] = np.clip(np.rint(matched_l), 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    matched = match_histograms(
        source_u8,
        reference_u8,
        channel_axis=-1 if source_u8.ndim == 3 else None,
    )
    return np.clip(np.rint(matched), 0, 255).astype(np.uint8)


def extract_colour_space_channels(img_rgb: np.ndarray) -> Dict[str, np.ndarray]:
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    return {
        "Gray": gray,
        "RGB_R": img_rgb[:, :, 0],
        "RGB_G": img_rgb[:, :, 1],
        "RGB_B": img_rgb[:, :, 2],
        "HSV_H": hsv[:, :, 0],
        "HSV_S": hsv[:, :, 1],
        "HSV_V": hsv[:, :, 2],
        "Lab_L": lab[:, :, 0],
        "Lab_a": lab[:, :, 1],
        "Lab_b": lab[:, :, 2],
        "YCrCb_Y": ycrcb[:, :, 0],
        "YCrCb_Cr": ycrcb[:, :, 1],
        "YCrCb_Cb": ycrcb[:, :, 2],
    }


def shannon_entropy(channel_u8: np.ndarray) -> float:
    hist = np.bincount(channel_u8.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def mutual_information(ch_a: np.ndarray, ch_b: np.ndarray, bins: int = 32) -> float:
    joint_hist, _, _ = np.histogram2d(ch_a.ravel(), ch_b.ravel(), bins=bins, range=[[0, 256], [0, 256]])
    pxy = joint_hist / joint_hist.sum()
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    nz = pxy > 0
    px_py = np.outer(px, py)
    return float(np.sum(pxy[nz] * np.log2(pxy[nz] / px_py[nz])))


def test_deterministic_lut_colourisation(
    gray_u8: np.ndarray,
    colour_rgb: np.ndarray,
) -> Dict[str, float]:
    g = gray_u8.ravel()
    r = colour_rgb[:, :, 0].ravel().astype(np.float64)
    gr = colour_rgb[:, :, 1].ravel().astype(np.float64)
    b = colour_rgb[:, :, 2].ravel().astype(np.float64)

    total = len(g)
    w_std_r = 0.0
    w_std_g = 0.0
    w_std_b = 0.0
    for val in np.unique(g):
        idx = g == val
        cnt = idx.sum()
        if cnt < 2:
            continue
        w = cnt / total
        w_std_r += w * float(np.std(r[idx]))
        w_std_g += w * float(np.std(gr[idx]))
        w_std_b += w * float(np.std(b[idx]))

    chroma = np.sqrt(((r - gr) ** 2 + (gr - b) ** 2 + (b - r) ** 2) / 3.0)
    return {
        "cond_std_R_given_gray": w_std_r,
        "cond_std_G_given_gray": w_std_g,
        "cond_std_B_given_gray": w_std_b,
        "mean_cond_std": (w_std_r + w_std_g + w_std_b) / 3.0,
        "mean_chroma": float(np.mean(chroma)),
        "max_chroma": float(np.max(chroma)),
    }


def compute_image_quality_metrics(
    channel_u8: np.ndarray,
    ref_gray_u8: np.ndarray,
    lesion_mask: np.ndarray | None = None,
) -> Dict[str, float]:
    ch_f = channel_u8.astype(np.float64)
    rms_contrast = float(np.std(ch_f))
    ent = shannon_entropy(channel_u8)
    mi_with_gray = mutual_information(channel_u8, ref_gray_u8)
    ssim_val = float(structural_similarity(ref_gray_u8, channel_u8, data_range=255))
    psnr_val = (
        float(peak_signal_noise_ratio(ref_gray_u8, channel_u8, data_range=255))
        if not np.array_equal(ref_gray_u8, channel_u8)
        else float("inf")
    )

    out = {
        "entropy": ent,
        "rms_contrast": rms_contrast,
        "mi_with_gray": mi_with_gray,
        "ssim_with_gray": ssim_val,
        "psnr_with_gray": psnr_val,
    }

    if lesion_mask is not None:
        m = lesion_mask.astype(bool)
        if m.any() and (~m).any():
            fg = ch_f[m]
            bg = ch_f[~m]
            cnr = abs(float(fg.mean() - bg.mean())) / (float(np.sqrt(0.5 * (fg.var() + bg.var()))) + 1e-7)
            out["cnr_lesion_bg"] = cnr
        else:
            out["cnr_lesion_bg"] = float("nan")

    return out
