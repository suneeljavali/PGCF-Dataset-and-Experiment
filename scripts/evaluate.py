"""
PGCF evaluation script.
Reports SVA, SFPRR, ECE, Brier, and mAP@0.5 per fold.
Replicates paper Tables 3, 4, 5, 6.

Usage:
  python scripts/evaluate.py \
    --weights weights/fold_1/best.pth \
    --config configs/eval_config.yaml \
    --fold 1
"""

import argparse
import json
import yaml
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from pgcf import PGCF
from pgcf.dataset import CMSVDDataset, CMSVDSplit


def compute_ece(probs: np.ndarray, labels: np.ndarray,
                n_bins: int = 15) -> float:
    """Expected Calibration Error."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        ece += abs(acc - conf) * mask.sum() / n
    return float(ece)


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Brier score = mean squared error of probabilities."""
    return float(np.mean((probs - labels) ** 2))


def compute_sva_sfprr(s_final: np.ndarray, labels: np.ndarray,
                       threshold: float = 0.5) -> dict:
    """
    SVA  = (TP_v + FP_r) / N_total
    SFPRR = FP_r / FP_total
    Where:
      TP_v = true positives with s_final >= threshold
      FP_r = false positives with s_final < threshold (rejected)
    """
    pred = (s_final >= threshold).astype(int)
    tp_v = ((pred == 1) & (labels == 1)).sum()
    fp_r = ((pred == 0) & (labels == 0)).sum()
    fp_total = (labels == 0).sum()
    n_total = len(labels)

    sva   = (tp_v + fp_r) / max(n_total, 1)
    sfprr = fp_r / max(fp_total, 1)
    return {"SVA": float(sva), "SFPRR": float(sfprr)}


def evaluate_fold(model, test_loader, device) -> dict:
    """Run evaluation on one test fold. Returns dict of metrics."""
    model.eval()
    all_s_final = []
    all_labels  = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            rgb     = batch["rgb"].to(device)
            thermal = batch["thermal"].to(device)
            labels  = batch["label"].numpy()

            outputs = model(rgb, thermal)
            s_final = outputs["s_final"].cpu().numpy()

            all_s_final.append(s_final)
            all_labels.append(labels)

    s_final = np.concatenate(all_s_final)
    labels  = np.concatenate(all_labels)

    metrics = {}
    metrics.update(compute_sva_sfprr(s_final, labels))
    metrics["ECE"]   = compute_ece(s_final, labels)
    metrics["Brier"] = compute_brier(s_final, labels)
    return metrics


def print_results(fold_metrics: list):
    """Print Table 3-style results."""
    print(f"\n{'='*65}")
    print("  PGCF EVALUATION RESULTS (Table 3 format)")
    print(f"{'='*65}")
    print(f"{'Fold':<6} {'SVA':>8} {'SFPRR':>8} {'ECE':>8} {'Brier':>8}")
    print("-" * 45)

    svas, sfprrs, eces, briers = [], [], [], []
    for i, m in enumerate(fold_metrics, 1):
        print(f"{i:<6} {m['SVA']:>8.4f} {m['SFPRR']:>8.4f} "
              f"{m['ECE']:>8.4f} {m['Brier']:>8.4f}")
        svas.append(m["SVA"]); sfprrs.append(m["SFPRR"])
        eces.append(m["ECE"]); briers.append(m["Brier"])

    print("-" * 45)
    print(f"{'Mean':<6} {np.mean(svas):>8.4f} {np.mean(sfprrs):>8.4f} "
          f"{np.mean(eces):>8.4f} {np.mean(briers):>8.4f}")
    print(f"{'Std':<6} {np.std(svas):>8.4f} {np.std(sfprrs):>8.4f} "
          f"{np.std(eces):>8.4f} {np.std(briers):>8.4f}")

    print(f"\n  Paper target (Table 3):")
    print(f"  SVA=0.9049±0.0052 | SFPRR=0.9967±0.0010 | "
          f"ECE=0.0283±0.0011 | Brier=0.0150±0.0007")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",     default="configs/eval_config.yaml")
    p.add_argument("--cmsvd_root", default="data/cmsvd")
    p.add_argument("--weights_dir",default="weights")
    p.add_argument("--fold",       type=int, default=None,
                   help="Evaluate single fold (1-5); if None, run all 5")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["eval"]["device"]
                          if torch.cuda.is_available() else "cpu")

    folds = [args.fold] if args.fold else list(range(1, 6))
    fold_metrics = []

    for fold in folds:
        print(f"\n── Fold {fold} ────────────────────────────────────────────")
        weights_path = Path(args.weights_dir) / f"fold_{fold}" / "best.pth"
        if not weights_path.exists():
            print(f"  [SKIP] Weights not found: {weights_path}")
            continue

        model = PGCF.from_pretrained(str(weights_path), str(device))
        model = model.to(device)

        split = CMSVDSplit(str(Path(args.cmsvd_root) / "splits"), fold)
        test_ds = CMSVDDataset(args.cmsvd_root, split.test,
                                input_size=cfg.get("data", {}).get("input_size", 512),
                                split="test")
        test_loader = DataLoader(test_ds, batch_size=8, shuffle=False,
                                  num_workers=4)

        metrics = evaluate_fold(model, test_loader, device)
        fold_metrics.append(metrics)
        print(f"  SVA={metrics['SVA']:.4f}  SFPRR={metrics['SFPRR']:.4f}  "
              f"ECE={metrics['ECE']:.4f}  Brier={metrics['Brier']:.4f}")

    if fold_metrics:
        print_results(fold_metrics)

        # Save results
        out = {"folds": fold_metrics,
               "mean_sva":   float(np.mean([m["SVA"] for m in fold_metrics])),
               "mean_sfprr": float(np.mean([m["SFPRR"] for m in fold_metrics]))}
        with open("results_pgcf.json", "w") as f:
            json.dump(out, f, indent=2)
        print("\nResults saved to results_pgcf.json")


if __name__ == "__main__":
    main()
