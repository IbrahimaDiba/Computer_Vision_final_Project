from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import compute_segmentation_metrics
from src.segmentation.classical import segment_threshold
from src.segmentation.unet import UNet, get_device


DATA_DIR = Path("data/processed/drr_bones")
CKPT_DIR = Path("results/checkpoints")
IMG_SIZE = 256


def load_image_3ch(modality: str, sample_id: str) -> np.ndarray:
    raw = cv2.imread(str(DATA_DIR / modality / f"{sample_id}.png"), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Missing {modality}/{sample_id}.png")
    if raw.ndim == 2:
        rgb = np.stack([raw, raw, raw], axis=-1)
    else:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def predict_unet(modality: str, sample_id: str, seed: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    rgb = load_image_3ch(modality, sample_id)
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

    model = UNet(in_channels=3, out_channels=1, base_channels=16).to(device)
    ckpt = CKPT_DIR / f"unet_{modality}_seed{seed}.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return rgb, prob >= 0.5


def error_overlay(gray: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    base = np.stack([gray, gray, gray], axis=-1).astype(np.float32) * 0.55
    tp = np.logical_and(pred, gt)
    fp = np.logical_and(pred, ~gt)
    fn = np.logical_and(~pred, gt)
    base[tp] = base[tp] * 0.4 + np.array([40, 210, 80], dtype=np.float32) * 0.6
    base[fp] = base[fp] * 0.3 + np.array([235, 50, 50], dtype=np.float32) * 0.7
    base[fn] = base[fn] * 0.3 + np.array([50, 120, 245], dtype=np.float32) * 0.7
    return np.clip(base, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results/figures/demo_live_output.png")
    args = parser.parse_args()

    test_df = pd.read_csv("splits/test.csv")
    sid = args.sample or test_df.iloc[0]["sample_id"]
    if sid not in set(test_df["sample_id"]):
        print(f"Available test samples: {', '.join(test_df['sample_id'].tolist()[:10])} ...")
        raise ValueError(f"{sid} is not in splits/test.csv")

    device = get_device()
    gray = cv2.resize(cv2.imread(str(DATA_DIR / "grey" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    gt = cv2.resize(cv2.imread(str(DATA_DIR / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 127

    otsu_pred = segment_threshold(gray, method="otsu", polarity="bright")
    m_otsu = compute_segmentation_metrics(otsu_pred, gt)

    results = [("Otsu (Grey)", gray, otsu_pred, m_otsu, True)]
    for mod, label in [
        ("grey", "U-Net Grey"),
        ("clahe", "U-Net CLAHE"),
        ("colour_jet", "U-Net JET"),
        ("colour_plasma", "U-Net PLASMA"),
    ]:
        rgb, pred = predict_unet(mod, sid, args.seed, device)
        m = compute_segmentation_metrics(pred, gt)
        results.append((label, rgb, pred, m, False))

    print(f"\nLive Demo Inference on unseen test patient: {sid} (seed={args.seed}, device={device})")
    print("-" * 72)
    for label, _, _, m, _ in results:
        print(f"  {label:<16s} | Dice={m['dice']:.4f} | IoU={m['iou']:.4f} | HD95={m['hd95']:5.2f} px")
    print("-" * 72)

    fig, axes = plt.subplots(2, len(results), figsize=(17, 6.8))
    for col, (label, img, pred, m, is_gray) in enumerate(results):
        if is_gray:
            axes[0, col].imshow(img, cmap="gray")
        else:
            axes[0, col].imshow(img)
        axes[0, col].contour(gt, colors="lime", linewidths=0.6)
        axes[0, col].set_title(f"{label}\nInput + GT Contour", fontsize=9.5)
        axes[0, col].axis("off")

        axes[1, col].imshow(error_overlay(gray, pred, gt))
        axes[1, col].set_title(f"Dice={m['dice']:.3f} | HD95={m['hd95']:.1f}px", fontsize=9.5)
        axes[1, col].axis("off")

    fig.suptitle(f"Live Inference Demo: {sid} (Green=TP, Red=FP, Blue=FN)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = Path(args.out)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison image -> {out_path}")


if __name__ == "__main__":
    main()
