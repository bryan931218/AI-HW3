#!/usr/bin/env python
"""Train Mask R-CNN for medical cell instance segmentation."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cellseg.data import RandomCropCellDataset, collate_fn, load_or_build_metadata, make_split
from cellseg.validation import evaluate_model
from cellseg.model import build_model, count_trainable_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, default=Path("dataset/train"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("runs/train"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--backbone", choices=("resnet50", "resnet101"), default="resnet50")
    parser.add_argument("--mask-head-layers", type=int, default=4)
    parser.add_argument("--samples-per-epoch", type=int, default=1600)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--train-all", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_ap50: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_ap50": best_ap50,
            "args": serializable_args,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.artifacts_dir / "train_metadata.json"
    records = load_or_build_metadata(args.train_dir, metadata_path)
    split = make_split(
        records=records,
        split_path=args.artifacts_dir / f"split_seed{args.seed}.json",
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    train_ids = [record["id"] for record in records] if args.train_all else split["train"]
    val_ids = [] if args.train_all else split["val"]
    dataset = RandomCropCellDataset(
        records=records,
        image_ids=train_ids,
        samples_per_epoch=args.samples_per_epoch,
        crop_size=args.crop_size,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collate_fn,
        persistent_workers=args.workers > 0,
    )
    model = build_model(
        backbone_name=args.backbone,
        min_size=args.crop_size,
        max_size=args.crop_size * 2,
        mask_head_layers=args.mask_head_layers,
    ).to(device)
    param_count = count_trainable_parameters(model)
    print(f"trainable_parameters={param_count:,}")
    if param_count >= 200_000_000:
        raise RuntimeError("Model exceeds 200M trainable-parameter limit.")

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    start_epoch = 0
    best_ap50 = -1.0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_ap50 = float(checkpoint.get("best_ap50", -1.0))

    total_steps = max(1, args.epochs * len(loader))
    warmup_steps = min(1000, max(50, len(loader)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    global_step = start_epoch * len(loader)
    history = []
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running_loss = 0.0
        start = time.time()
        for step, (images, targets) in enumerate(loader):
            images = [image.to(device, non_blocking=True) for image in images]
            targets = [
                {key: value.to(device, non_blocking=True) for key, value in target.items()}
                for target in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                losses = model(images, targets)
                loss = sum(loss_value for loss_value in losses.values())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.detach().cpu())
            global_step += 1
            if (step + 1) % 50 == 0:
                avg_loss = running_loss / (step + 1)
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"epoch={epoch + 1}/{args.epochs} step={step + 1}/{len(loader)} "
                    f"loss={avg_loss:.4f} lr={lr:.6f}"
                )
        avg_loss = running_loss / max(1, len(loader))
        elapsed = time.time() - start
        metrics = {"segm_ap50": None}
        should_eval = bool(val_ids) and (
            (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs
        )
        if should_eval:
            metrics = evaluate_model(
                model=model,
                records=records,
                val_ids=val_ids,
                device=device,
                output_json=args.artifacts_dir / f"val_predictions_epoch{epoch + 1}.json",
            )
            ap50 = metrics["segm_ap50"]
            if ap50 > best_ap50:
                best_ap50 = ap50
                save_checkpoint(
                    args.artifacts_dir / "best.pt",
                    model,
                    optimizer,
                    epoch,
                    best_ap50,
                    args,
                )
        save_checkpoint(
            args.artifacts_dir / "last.pt",
            model,
            optimizer,
            epoch,
            best_ap50,
            args,
        )
        row = {
            "epoch": epoch + 1,
            "loss": avg_loss,
            "elapsed_sec": elapsed,
            "lr": optimizer.param_groups[0]["lr"],
            "metrics": metrics,
            "best_ap50": best_ap50,
        }
        history.append(row)
        (args.artifacts_dir / "history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
