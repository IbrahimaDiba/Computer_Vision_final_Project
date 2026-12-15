from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

from src.evaluation.metrics import compute_segmentation_metrics, paired_significance_test
from src.segmentation.unet import BCEDiceLoss, UNet, get_device, seed_everything


DATA_DIR = Path("data/processed/drr_bones")
CKPT_DIR = Path("results/checkpoints")
PREDS_DIR = Path("results/preds")
TABLES_DIR = Path("results/tables")


class DRRSegmentationDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        modality: str,
        img_size: int = 256,
        augment: bool = False,
    ) -> None:
        self.sample_ids = df["sample_id"].tolist()
        self.modality = modality
        self.img_size = img_size
        self.augment = augment

        self.images: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        for sid in self.sample_ids:
            img_path = DATA_DIR / modality / f"{sid}.png"
            raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise FileNotFoundError(img_path)
            if raw.ndim == 2:
                rgb = np.stack([raw, raw, raw], axis=-1)
            else:
                rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)

            msk = cv2.imread(str(DATA_DIR / "masks" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
            msk = cv2.resize(msk, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            msk = (msk > 127).astype(np.float32)

            self.images.append(rgb)
            self.masks.append(msk)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        img = torch.from_numpy(self.images[idx]).permute(2, 0, 1).float() / 255.0
        msk = torch.from_numpy(self.masks[idx]).unsqueeze(0).float()

        if self.augment:
            if torch.rand(1).item() < 0.5:
                img = TF.hflip(img)
                msk = TF.hflip(msk)
            angle = (torch.rand(1).item() * 2.0 - 1.0) * 10.0
            scale = 0.95 + torch.rand(1).item() * 0.10
            img = TF.affine(img, angle=angle, translate=[0, 0], scale=scale, shear=[0.0, 0.0], interpolation=TF.InterpolationMode.BILINEAR)
            msk = TF.affine(msk, angle=angle, translate=[0, 0], scale=scale, shear=[0.0, 0.0], interpolation=TF.InterpolationMode.NEAREST)

        return img, msk, self.sample_ids[idx]


@torch.no_grad()
def evaluate_val_dice_fast(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    dices = []
    for imgs, masks, _ in loader:
        imgs = imgs.to(device)
        masks = masks.to(device)
        preds = (torch.sigmoid(model(imgs)) >= 0.5).float()
        inter = (preds * masks).sum(dim=(1, 2, 3))
        denom = preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
        batch_dice = torch.where(denom > 0, (2.0 * inter + 1e-7) / (denom + 1e-7), torch.ones_like(denom))
        dices.extend(batch_dice.cpu().tolist())
    return float(np.mean(dices))


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    save_pred_dir: Path | None = None,
) -> list[dict]:
    model.eval()
    if save_pred_dir is not None:
        save_pred_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for imgs, masks, sids in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        probs = torch.sigmoid(logits).cpu().numpy()
        gt_np = masks.numpy()

        for b, sid in enumerate(sids):
            pred_bin = probs[b, 0] >= 0.5
            gt_bin = gt_np[b, 0] >= 0.5
            m = compute_segmentation_metrics(pred_bin, gt_bin)
            m["sample_id"] = sid
            rows.append(m)
            if save_pred_dir is not None:
                cv2.imwrite(str(save_pred_dir / f"{sid}.png"), (pred_bin.astype(np.uint8)) * 255)
    return rows


def train_one_run(
    modality: str,
    seed: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    epochs: int,
    batch_size: int,
    lr: float,
    img_size: int,
    base_channels: int,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    seed_everything(seed)
    t0 = time.time()

    train_ds = DRRSegmentationDataset(train_df, modality, img_size=img_size, augment=True)
    val_ds = DRRSegmentationDataset(val_df, modality, img_size=img_size, augment=False)
    test_ds = DRRSegmentationDataset(test_df, modality, img_size=img_size, augment=False)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = UNet(in_channels=3, out_channels=1, base_channels=base_channels).to(device)
    criterion = BCEDiceLoss(bce_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_dice = -1.0
    best_epoch = 0
    ckpt_path = CKPT_DIR / f"unet_{modality}_seed{seed}.pt"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        n_batches = 0
        for imgs, masks, _ in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        val_dice = evaluate_val_dice_fast(model, val_loader, device)
        history.append({"epoch": ep, "train_loss": train_loss / max(1, n_batches), "val_dice": val_dice})

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_epoch = ep
            torch.save(model.state_dict(), ckpt_path)

    pd.DataFrame(history).to_csv(TABLES_DIR / f"unet_history_{modality}_seed{seed}.csv", index=False)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    pred_dir = PREDS_DIR / f"{modality}_seed{seed}"
    test_rows = evaluate_loader(model, test_loader, device, save_pred_dir=pred_dir)
    for r in test_rows:
        r["modality"] = modality
        r["seed"] = seed

    df_t = pd.DataFrame(test_rows)
    elapsed = time.time() - t0
    run_summary = {
        "modality": modality,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_dice": round(best_val_dice, 4),
        "test_dice": round(float(df_t["dice"].mean()), 4),
        "test_iou": round(float(df_t["iou"].mean()), 4),
        "test_hd": round(float(df_t["hd"].mean()), 2),
        "test_hd95": round(float(df_t["hd95"].mean()), 2),
        "test_precision": round(float(df_t["precision"].mean()), 4),
        "test_recall": round(float(df_t["recall"].mean()), 4),
        "elapsed_sec": round(elapsed, 1),
    }
    print(
        f"  [{modality:<20s} | seed={seed}] best_ep={best_epoch:2d} | val_dice={best_val_dice:.4f} "
        f"| TEST Dice={run_summary['test_dice']:.4f}, IoU={run_summary['test_iou']:.4f}, "
        f"HD95={run_summary['test_hd95']:.2f} px ({elapsed:.1f}s)",
        flush=True,
    )
    return run_summary, test_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=["grey", "clahe", "colour_jet", "colour_plasma", "colour_jet_histmatch"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=16)
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(
        f"Training controlled U-Net (base_ch={args.base_channels}) on device={device} "
        f"| modalities={args.modalities} | seeds={args.seeds} | epochs={args.epochs}",
        flush=True,
    )

    train_df = pd.read_csv("splits/train.csv")
    val_df = pd.read_csv("splits/val.csv")
    test_df = pd.read_csv("splits/test.csv")

    run_summaries = []
    all_per_image = []

    for mod in args.modalities:
        for seed in args.seeds:
            rs, pi = train_one_run(
                modality=mod,
                seed=seed,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                img_size=args.img_size,
                base_channels=args.base_channels,
                device=device,
            )
            run_summaries.append(rs)
            all_per_image.extend(pi)

    df_runs = pd.DataFrame(run_summaries)
    df_pi = pd.DataFrame(all_per_image)
    df_runs.to_csv(TABLES_DIR / "unet_runs_per_seed.csv", index=False)
    df_pi.to_csv(TABLES_DIR / "unet_per_image_results.csv", index=False)

    agg = (
        df_runs.groupby("modality", sort=False)[["test_dice", "test_iou", "test_hd", "test_hd95", "test_precision", "test_recall"]]
        .agg(["mean", "std"])
    )
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(TABLES_DIR / "unet_results_summary.csv", index=False)

    print("\n" + "=" * 80)
    print("CONTROLLED U-NET SUMMARY (Mean +/- SD across 3 random seeds on fixed Test Set)")
    print("=" * 80)
    for _, r in agg.iterrows():
        print(
            f"  {r['modality']:<22s} | Dice={r['test_dice_mean']:.4f}±{r['test_dice_std']:.4f} "
            f"| IoU={r['test_iou_mean']:.4f}±{r['test_iou_std']:.4f} "
            f"| HD95={r['test_hd95_mean']:5.2f}±{r['test_hd95_std']:4.2f} px"
        )

    img_avg = df_pi.groupby(["modality", "sample_id"])[["dice", "iou", "hd95"]].mean().reset_index()
    stat_rows = []
    comparisons = [
        ("grey", "clahe"),
        ("grey", "colour_jet"),
        ("clahe", "colour_jet"),
        ("grey", "colour_plasma"),
        ("colour_jet", "colour_plasma"),
        ("colour_jet", "colour_jet_histmatch"),
    ]
    for a, b in comparisons:
        if a not in args.modalities or b not in args.modalities:
            continue
        sub_a = img_avg[img_avg["modality"] == a].sort_values("sample_id")
        sub_b = img_avg[img_avg["modality"] == b].sort_values("sample_id")
        for metric in ("dice", "iou", "hd95"):
            res = paired_significance_test(sub_a[metric], sub_b[metric])
            stat_rows.append({"comparison": f"{b} vs {a}", "metric": metric, **res})

    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(TABLES_DIR / "unet_statistical_tests.csv", index=False)
    print("\nPaired Statistical Significance Tests (Test Set, seed-averaged per image):")
    for _, r in df_stats[df_stats["metric"] == "dice"].iterrows():
        print(
            f"  {r['comparison']:<32s} | diff={r['mean_diff_b_minus_a']:+.4f} "
            f"| paired t p={r['t_pval']:.4g} | Wilcoxon p={r['wilcoxon_pval']:.4g}"
        )


if __name__ == "__main__":
    main()
