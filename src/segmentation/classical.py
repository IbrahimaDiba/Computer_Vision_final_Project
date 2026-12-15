from __future__ import annotations

from typing import Literal, Tuple

import cv2
import numpy as np
from skimage.morphology import remove_small_objects


def postprocess_mask(
    mask: np.ndarray,
    morph_kernel: int = 5,
    min_area: int = 64,
    keep_largest: bool = False,
) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    if morph_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)

    m_bool = m.astype(bool)
    if min_area > 0 and m_bool.any():
        m_bool = remove_small_objects(m_bool, min_size=min_area)

    if keep_largest and m_bool.any():
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m_bool.astype(np.uint8), connectivity=8)
        if num_labels > 1:
            largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            m_bool = labels == largest_idx

    return m_bool


def segment_threshold(
    channel_u8: np.ndarray,
    method: Literal["otsu", "adaptive"] = "otsu",
    polarity: Literal["dark", "bright"] = "dark",
    blur_ksize: int = 5,
    morph_kernel: int = 5,
    min_area: int = 64,
) -> np.ndarray:
    img = channel_u8.astype(np.uint8)
    if blur_ksize > 1:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)

    if method == "otsu":
        flag = cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
        _, binary = cv2.threshold(img, 0, 255, flag + cv2.THRESH_OTSU)
    elif method == "adaptive":
        flag = cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
        binary = cv2.adaptiveThreshold(
            img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, flag, blockSize=31, C=5
        )
    else:
        raise ValueError(f"Unknown thresholding method: {method}")

    return postprocess_mask(binary > 0, morph_kernel=morph_kernel, min_area=min_area)


def segment_kmeans(
    img_u8: np.ndarray,
    k: int = 3,
    target_cluster: Literal["lowest", "highest"] = "lowest",
    seed: int = 42,
    morph_kernel: int = 5,
    min_area: int = 64,
) -> np.ndarray:
    h, w = img_u8.shape[:2]
    if img_u8.ndim == 2:
        pixels = img_u8.reshape(-1, 1).astype(np.float32)
    else:
        pixels = img_u8.reshape(-1, img_u8.shape[2]).astype(np.float32)

    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, attempts=3, flags=cv2.KMEANS_PP_CENTERS
    )
    labels_2d = labels.reshape(h, w)

    scores = centers.mean(axis=1)
    chosen = int(np.argmin(scores)) if target_cluster == "lowest" else int(np.argmax(scores))
    binary = labels_2d == chosen
    return postprocess_mask(binary, morph_kernel=morph_kernel, min_area=min_area)


def select_best_polarity_on_val(
    channels_val: list[np.ndarray],
    masks_val: list[np.ndarray],
    method: Literal["otsu", "adaptive", "kmeans"],
    seed: int = 42,
) -> Tuple[str, float]:
    from src.evaluation.metrics import dice_score

    candidates = ["dark", "bright"] if method in ("otsu", "adaptive") else ["lowest", "highest"]
    best_opt = candidates[0]
    best_dice = -1.0

    for opt in candidates:
        dices = []
        for ch, m in zip(channels_val, masks_val):
            if method in ("otsu", "adaptive"):
                pred = segment_threshold(ch, method=method, polarity=opt)  # type: ignore[arg-type]
            else:
                pred = segment_kmeans(ch, k=3, target_cluster=opt, seed=seed)  # type: ignore[arg-type]
            dices.append(dice_score(pred, m))
        mean_d = float(np.mean(dices)) if dices else 0.0
        if mean_d > best_dice:
            best_dice = mean_d
            best_opt = opt
    return best_opt, best_dice
