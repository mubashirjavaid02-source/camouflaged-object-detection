import argparse
import csv
import logging
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from dataset import CODDataset, find_pairs, split_pairs
from model import UNet


def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    union = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


@torch.no_grad()
def metrics(logits, target, eps=1e-6):
    pred = (torch.sigmoid(logits) > 0.5).float()
    inter = (pred * target).sum((1, 2, 3))
    union = pred.sum((1, 2, 3)) + target.sum((1, 2, 3)) - inter
    iou = ((inter + eps) / (union + eps)).mean().item()
    dice = ((2 * inter + eps) / (pred.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean().item()
    mae = (torch.sigmoid(logits) - target).abs().mean().item()
    return iou, dice, mae


def save_sample(model, ds, device, path, idx=0):
    """Input | Ground truth | Prediction ek image mein save karta hai (README ke liye)."""
    model.eval()
    img, mask = ds[idx]
    with torch.no_grad():
        pred = (torch.sigmoid(model(img.unsqueeze(0).to(device))) > 0.5).float().cpu()[0, 0]
    mean = torch.tensor(ds.MEAN).view(3, 1, 1)
    std = torch.tensor(ds.STD).view(3, 1, 1)
    rgb = ((img * std + mean).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
    gt = np.repeat((mask[0].numpy() * 255).astype(np.uint8)[..., None], 3, 2)
    pr = np.repeat((pred.numpy() * 255).astype(np.uint8)[..., None], 3, 2)
    Image.fromarray(np.concatenate([rgb, gt, pr], 1)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", required=True, help="folder with RGB images")
    ap.add_argument("--mask_dir", required=True, help="folder with ground-truth masks")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(os.path.join(args.out_dir, "train.log")), logging.StreamHandler()])
    log = logging.info

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = find_pairs(args.img_dir, args.mask_dir)
    assert pairs, "Koi image-mask pair nahi mila. img_dir / mask_dir path check karo."
    train_pairs, val_pairs = split_pairs(pairs)
    log(f"device={device} total={len(pairs)} train={len(train_pairs)} val={len(val_pairs)}")

    train_ds = CODDataset(train_pairs, args.size, train=True)
    val_ds = CODDataset(val_pairs, args.size, train=False)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=2)

    model = UNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()

    csv_path = os.path.join(args.out_dir, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_iou", "val_dice", "val_mae"])

    best_iou = -1.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = bce(out, y) + dice_loss(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item() * x.size(0)
        tr_loss /= len(train_ds)

        model.eval()
        va_loss = iou = dice = mae = 0.0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                out = model(x)
                n = x.size(0)
                va_loss += (bce(out, y) + dice_loss(out, y)).item() * n
                i, d, m = metrics(out, y)
                iou += i * n; dice += d * n; mae += m * n
        N = len(val_ds)
        va_loss, iou, dice, mae = va_loss / N, iou / N, dice / N, mae / N

        log(f"epoch {ep}/{args.epochs} train_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
            f"IoU={iou:.4f} Dice={dice:.4f} MAE={mae:.4f} ({time.time() - t0:.1f}s)")
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, tr_loss, va_loss, iou, dice, mae])

        if iou > best_iou:
            best_iou = iou
            torch.save(model.state_dict(), os.path.join(args.out_dir, "unet_best.pth"))
            log(f"  -> best model saved (IoU={best_iou:.4f})")

    torch.save(model.state_dict(), os.path.join(args.out_dir, "unet_last.pth"))
    model.load_state_dict(torch.load(os.path.join(args.out_dir, "unet_best.pth"), map_location=device))
    save_sample(model, val_ds, device, os.path.join(args.out_dir, "sample_prediction.png"))
    log("Done. Outputs saved in " + args.out_dir)


if __name__ == "__main__":
    main()