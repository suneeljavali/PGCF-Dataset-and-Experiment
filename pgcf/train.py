"""
PGCF training loop with 5-fold cross-validation.
Paper Section 4.2, Training configuration.
"""

import os
import yaml
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .model import PGCF
from .dataset import CMSVDDataset, CMSVDSplit


def train_one_fold(model, train_loader, val_loader, cfg, fold, writer):
    device = torch.device(cfg["training"]["device"]
                          if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    lw = {
        "det": cfg["training"]["lambda_det"],
        "kcl": cfg["training"]["lambda_kcl"],
        "gtc": cfg["training"]["lambda_gtc"],
        "ev":  cfg["training"]["lambda_ev"],
    }

    best_val_loss = float("inf")
    save_dir = Path("weights") / f"fold_{fold}"
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg["training"]["num_epochs"]):
        model.train()
        pbar = tqdm(train_loader, desc=f"Fold {fold} Epoch {epoch+1}")
        for batch in pbar:
            rgb     = batch["rgb"].to(device)
            thermal = batch["thermal"].to(device)
            labels  = batch["label"].to(device)

            outputs = model(rgb, thermal)
            losses  = model.compute_loss(outputs, labels, lw)

            opt.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            pbar.set_postfix({"loss": f"{losses['total'].item():.4f}"})

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                rgb     = batch["rgb"].to(device)
                thermal = batch["thermal"].to(device)
                labels  = batch["label"].to(device)
                outputs = model(rgb, thermal)
                losses  = model.compute_loss(outputs, labels, lw)
                val_losses.append(losses["total"].item())

        val_loss = sum(val_losses) / len(val_losses)
        writer.add_scalar(f"Fold{fold}/val_loss", val_loss, epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "config": cfg["model"],
                "fold": fold,
            }, save_dir / "best.pth")

    return best_val_loss


def train(config_path: str):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    splits_dir = Path(cfg["data"]["cmsvd_root"]) / "splits"
    writer = SummaryWriter("runs/pgcf_5fold")

    fold_results = []
    for fold in range(1, 6):
        print(f"\n{'='*60}")
        print(f"FOLD {fold} / 5")
        print(f"{'='*60}")

        split = CMSVDSplit(str(splits_dir), fold)

        train_ds = CMSVDDataset(
            cfg["data"]["cmsvd_root"], split.train,
            input_size=cfg["data"]["input_size"], split="train"
        )
        val_ds = CMSVDDataset(
            cfg["data"]["cmsvd_root"], split.val,
            input_size=cfg["data"]["input_size"], split="val"
        )

        train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"],
                                   shuffle=True, num_workers=cfg["training"]["num_workers"],
                                   pin_memory=True, drop_last=True)
        val_loader   = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"],
                                   shuffle=False, num_workers=cfg["training"]["num_workers"])

        model = PGCF(
            num_parts=cfg["model"]["num_parts"],
            d_embed=cfg["model"]["d_embed"],
            num_heads=cfg["model"]["num_heads"],
            reduction_ratio=cfg["model"]["reduction_ratio"],
        )

        val_loss = train_one_fold(model, train_loader, val_loader, cfg, fold, writer)
        fold_results.append(val_loss)
        print(f"Fold {fold} best val loss: {val_loss:.4f}")

    print(f"\n5-fold CV mean val loss: {sum(fold_results)/5:.4f}")
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()
    train(args.config)
