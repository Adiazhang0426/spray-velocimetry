"""Train the liquid U-Net. Choose a checkpoint by mean per-pressure Dice."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from spray.dataset import LiquidPairDataset
from spray.model import LiquidMaskUNet


class MaskLoss(torch.nn.Module):
    def __init__(self, pos_weight: float) -> None:
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)
        probabilities = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probabilities * target).sum(dim=dims)
        denominator = probabilities.sum(dim=dims) + target.sum(dim=dims)
        dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
        return bce + dice, bce.detach(), dice.detach()


def load_data(root, split, protocol):
    items = []
    start, stop = protocol["blocks"][split]
    seen = set()
    with (root / split / "frames.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = row["pressure_kpa"]
            side = row["exposure"]
            i, j = int(row["liquid_pair"]), int(row["gas_pair"])
            if p not in protocol["pressures"] or side not in ("A", "B") or i == j:
                raise ValueError("Inconsistent pairing record")
            for phase, index in (("liquid", i), ("gas", j)):
                key = p, phase, index, side
                if key in seen or not start <= index < stop:
                    raise ValueError("Reused or out-of-block exposure")
                seen.add(key)
            items.append((root / row["mix"], root / row["mask"], p))
    if len(items) != (stop-start)*2*len(protocol["pressures"]):
        raise ValueError(f"Incomplete block {split}")
    return items


def _loader(
    pairs,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    augment: bool,
    min_label_area: int,
) -> DataLoader:
    dataset = LiquidPairDataset(pairs, augment=augment, min_label_area=min_label_area)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=False,
    )


def _train_one_epoch(model, criterion, optimizer, scaler, loader, device) -> dict[str, float]:
    model.train()
    total = bce_total = dice_total = 0.0
    seen = 0
    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss, bce, dice = criterion(logits, masks)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        batch = images.shape[0]
        total += float(loss.detach()) * batch
        bce_total += float(bce) * batch
        dice_total += float(dice) * batch
        seen += batch
    return {
        "train_loss": total / max(seen, 1),
        "train_bce": bce_total / max(seen, 1),
        "train_dice_loss": dice_total / max(seen, 1),
    }


@torch.no_grad()
def selection_score(model, loader, device, pressures):
    """Pool pixels within each pressure, then give each pressure equal weight."""
    model.eval()
    counts = {p: np.zeros(3, dtype=np.float64) for p in pressures}
    for images, masks, labels in loader:
        images = images.to(device, non_blocking=True)
        truth = masks.to(device, non_blocking=True) >= 0.5
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
        prediction = torch.sigmoid(logits) >= 0.5
        for p, pred, ref in zip(labels, prediction, truth):
            counts[p] += [int((pred & ref).sum()), int((pred & ~ref).sum()), int((~pred & ref).sum())]

    def dice(tp, fp, fn):
        return 2 * tp / max(2 * tp + fp + fn, 1)

    scores = [dice(*counts[p]) for p in pressures]
    return {"val_dice": float(dice(*sum(counts.values()))), "val_macro_dice": float(np.mean(scores))}


def save_weights(path, model, settings, epoch, val):
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(), "epoch": epoch,
        "val_dice": val["val_dice"], "val_macro_dice": val["val_macro_dice"],
        **{key: settings[key] for key in ("base_channels", "threshold", "min_label_area",
                                         "pos_weight", "protocol_sha256", "selection")},
    }, tmp)
    tmp.replace(path)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run(args):
    cv2.setNumThreads(0)
    _set_seed(args.seed)
    device = torch.device(args.device)
    protocol_file = args.data / "protocol.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if protocol["blocks"]["train"][1] > protocol["blocks"]["val"][0]:
        raise ValueError("Overlapping training and selection blocks")
    train = load_data(args.data, "train", protocol)
    val = load_data(args.data, "val", protocol)
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    settings = dict(
        pressures=protocol["pressures"], train_images=len(train), val_images=len(val),
        protocol_sha256=hashlib.sha256(protocol_file.read_bytes()).hexdigest(),
        gray_threshold=40, min_label_area=9, val_min_label_area=1,
        threshold=0.5, pos_weight=3.0, base_channels=32, seed=args.seed,
        batch_size=args.batch_size, num_workers=args.num_workers, epochs=args.epochs,
        optimizer="AdamW", lr=3e-4, weight_decay=1e-4, scheduler="CosineAnnealingLR",
        eta_min=1e-6, selection="val_macro_dice", patience=10, torch_version=str(torch.__version__),
    )
    (dest / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    train_loader = _loader(train, args.batch_size, args.num_workers, shuffle=True, augment=True,
                           min_label_area=settings["min_label_area"])
    val_loader = _loader(val, args.batch_size, args.num_workers, shuffle=False, augment=False,
                         min_label_area=settings["val_min_label_area"])
    model = LiquidMaskUNet(base_channels=settings["base_channels"]).to(device)
    loss = MaskLoss(settings["pos_weight"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=settings["eta_min"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, best_epoch = -1.0, 0
    with (dest / "history.csv").open("x", newline="", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            lr = opt.param_groups[0]["lr"]
            tr = _train_one_epoch(model, loss, opt, scaler, train_loader, device)
            vs = selection_score(model, val_loader, device, protocol["pressures"])
            row = dict(epoch=epoch, lr=lr, **tr, **vs)
            if not all(math.isfinite(v) for v in row.values()):
                raise RuntimeError(f"Non-finite result: {row}")
            if epoch == 1:
                writer = csv.DictWriter(history, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            history.flush()
            scheduler.step()
            score = vs["val_macro_dice"]
            save_weights(dest / "last.pt", model, settings, epoch, vs)
            if score > best:
                best, best_epoch = score, epoch
                save_weights(dest / "best.pt", model, settings, epoch, vs)
            print(f"Epoch {epoch:02d} loss={tr['train_loss']:.5f} macro Dice={score:.5f} "
                  f"pooled Dice={vs['val_dice']:.5f} best={best:.5f} at {best_epoch}", flush=True)
            if epoch - best_epoch >= settings["patience"]:
                print("Early stop.", flush=True)
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("Check epochs, batch size and worker count")
    run(args)


if __name__ == "__main__":
    main()
