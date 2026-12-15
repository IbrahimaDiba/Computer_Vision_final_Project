from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from scipy import ndimage, stats


def _validate_binary_masks(pred: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pred_b = np.asarray(pred, dtype=bool)
    target_b = np.asarray(target, dtype=bool)
    if pred_b.shape != target_b.shape:
        raise ValueError(f"Shape mismatch: pred {pred_b.shape} vs target {target_b.shape}")
    return pred_b, target_b


def dice_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    pred_b, target_b = _validate_binary_masks(pred, target)
    inter = np.logical_and(pred_b, target_b).sum(dtype=np.float64)
    denom = pred_b.sum(dtype=np.float64) + target_b.sum(dtype=np.float64)
    if denom == 0:
        return 1.0
    return float((2.0 * inter + eps) / (denom + eps))


def iou_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-7) -> float:
    pred_b, target_b = _validate_binary_masks(pred, target)
    inter = np.logical_and(pred_b, target_b).sum(dtype=np.float64)
    union = np.logical_or(pred_b, target_b).sum(dtype=np.float64)
    if union == 0:
        return 1.0
    return float((inter + eps) / (union + eps))


def _surface_distances(mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    struct = ndimage.generate_binary_structure(mask_a.ndim, 1)
    border_a = np.logical_xor(mask_a, ndimage.binary_erosion(mask_a, structure=struct, border_value=0))
    border_b = np.logical_xor(mask_b, ndimage.binary_erosion(mask_b, structure=struct, border_value=0))

    if not border_a.any() or not border_b.any():
        return np.array([], dtype=np.float64)

    dt_b = ndimage.distance_transform_edt(~border_b)
    return dt_b[border_a]


def hausdorff_distances(pred: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    pred_b, target_b = _validate_binary_masks(pred, target)
    p_any = bool(pred_b.any())
    t_any = bool(target_b.any())

    if not p_any and not t_any:
        return 0.0, 0.0
    if p_any != t_any:
        diag = float(np.hypot(*pred_b.shape))
        return diag, diag

    d_pt = _surface_distances(pred_b, target_b)
    d_tp = _surface_distances(target_b, pred_b)
    all_d = np.concatenate([d_pt, d_tp])
    hd = float(max(d_pt.max(), d_tp.max()))
    hd95 = float(np.percentile(all_d, 95))
    return hd, hd95


def compute_segmentation_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    pred_b, target_b = _validate_binary_masks(pred, target)
    tp = np.logical_and(pred_b, target_b).sum(dtype=np.float64)
    fp = np.logical_and(pred_b, ~target_b).sum(dtype=np.float64)
    fn = np.logical_and(~pred_b, target_b).sum(dtype=np.float64)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    hd, hd95 = hausdorff_distances(pred_b, target_b)

    return {
        "dice": dice_score(pred_b, target_b),
        "iou": iou_score(pred_b, target_b),
        "hd": hd,
        "hd95": hd95,
        "precision": precision,
        "recall": recall,
    }


def paired_significance_test(scores_a: Iterable[float], scores_b: Iterable[float]) -> Dict[str, float]:
    a = np.asarray(list(scores_a), dtype=np.float64)
    b = np.asarray(list(scores_b), dtype=np.float64)
    diff = b - a

    t_stat, t_pval = stats.ttest_rel(b, a, nan_policy="omit")
    try:
        if np.allclose(diff, 0.0):
            w_stat, w_pval = 0.0, 1.0
        else:
            w_stat, w_pval = stats.wilcoxon(diff)
    except ValueError:
        w_stat, w_pval = float("nan"), float("nan")

    return {
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "mean_diff_b_minus_a": float(np.mean(diff)),
        "t_stat": float(t_stat),
        "t_pval": float(t_pval),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_pval": float(w_pval),
    }
