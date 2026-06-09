"""
PGCF visualisation utilities.
Generates reliability diagrams, part-graph overlays, and score histograms.

Usage:
  python scripts/visualise.py --mode reliability --results results_pgcf.json
  python scripts/visualise.py --mode parts --cmsvd_root data/cmsvd --sample_id 1
  python scripts/visualise.py --mode histogram --weights weights/fold_1/best.pth
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from pgcf import PGCF, PART_NAMES, KINEMATIC_EDGES
from pgcf.dataset import CMSVDDataset, CMSVDSplit


def plot_reliability_diagram(probs: np.ndarray, labels: np.ndarray,
                              n_bins: int = 15, out_path: str = "reliability.png"):
    """Plot expected calibration reliability diagram."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_accs, bin_confs, bin_counts = [], [], []

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        bin_accs.append(labels[mask].mean())
        bin_confs.append(probs[mask].mean())
        bin_counts.append(mask.sum())

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.bar(bin_confs, bin_accs, width=1.0 / n_bins, alpha=0.6,
           edgecolor="black", label="Model")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("PGCF Reliability Diagram")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved reliability diagram -> {out_path}")


def plot_part_graph(bboxes: np.ndarray, visibility: np.ndarray,
                    out_path: str = "part_graph.png"):
    """Draw anatomical part graph with kinematic edges."""
    fig, ax = plt.subplots(figsize=(5, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(PART_NAMES)))

    centres = []
    for i, (name, color) in enumerate(zip(PART_NAMES, colors)):
        if visibility[i] < 0.5:
            continue
        x, y, w, h = bboxes[i]
        rect = plt.Rectangle((x, y), w, h, fill=False, edgecolor=color,
                              linewidth=2, label=name)
        ax.add_patch(rect)
        centres.append((x + w / 2, y + h / 2, i))

    for i, j in KINEMATIC_EDGES:
        ci = next((c for c in centres if c[2] == i), None)
        cj = next((c for c in centres if c[2] == j), None)
        if ci and cj:
            ax.plot([ci[0], cj[0]], [ci[1], cj[1]], "gray", linewidth=1.5, alpha=0.7)

    ax.set_xlim(0, max(bboxes[:, 0].max() + bboxes[:, 2].max(), 1))
    ax.set_ylim(max(bboxes[:, 1].max() + bboxes[:, 3].max(), 1), 0)
    ax.set_title("Anatomical Part Graph")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved part graph -> {out_path}")


def plot_score_histogram(s_final: np.ndarray, out_path: str = "s_final_hist.png"):
    """Histogram of verification scores."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s_final, bins=30, color="steelblue", edgecolor="white")
    ax.axvline(s_final.mean(), color="red", linestyle="--",
               label=f"mean={s_final.mean():.3f}")
    ax.set_xlabel("S_final")
    ax.set_ylabel("Count")
    ax.set_title("PGCF Verification Score Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved histogram -> {out_path}")


def collect_scores(model, cmsvd_root: str, fold: int, device) -> tuple:
    """Run model on test fold and collect s_final + labels."""
    split = CMSVDSplit(str(Path(cmsvd_root) / "splits"), fold)
    ds = CMSVDDataset(cmsvd_root, split.test, split="test")
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    all_s, all_y = [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Collecting scores"):
            rgb = batch["rgb"].to(device)
            thermal = batch["thermal"].to(device)
            out = model(rgb, thermal)
            all_s.append(out["s_final"].cpu().numpy())
            all_y.append(batch["label"].numpy())
    return np.concatenate(all_s), np.concatenate(all_y)


def main():
    p = argparse.ArgumentParser(description="PGCF visualisation")
    p.add_argument("--mode", choices=["reliability", "parts", "histogram"],
                   default="histogram")
    p.add_argument("--config", default="configs/eval_config.yaml")
    p.add_argument("--cmsvd_root", default="data/cmsvd")
    p.add_argument("--weights", default="weights/fold_1/best.pth")
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--sample_id", type=int, default=1)
    p.add_argument("--output", default="figures")
    args = p.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "parts":
        ann_path = Path(args.cmsvd_root) / "annotations" / "cmsvd_annotations.json"
        if not ann_path.exists():
            print(f"Annotations not found: {ann_path}")
            print("Run scripts/build_cmsvd.py first.")
            return
        with open(ann_path) as f:
            data = json.load(f)
        anns = data.get("annotations", [])
        if not anns:
            print("No annotations to visualise.")
            return
        ann = anns[min(args.sample_id - 1, len(anns) - 1)]
        bboxes = np.zeros((len(PART_NAMES), 4))
        vis = np.zeros(len(PART_NAMES))
        for i, pname in enumerate(PART_NAMES):
            pd = ann.get("parts", {}).get(pname, {})
            if pd.get("visible", False):
                bboxes[i] = pd.get("bbox", [0, 0, 0, 0])
                vis[i] = 1.0
        plot_part_graph(bboxes, vis, str(out_dir / "part_graph.png"))
        return

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"Weights not found: {weights_path}")
        print("Visualising with untrained model for demo purposes.")
        model = PGCF(pretrained=False)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = PGCF.from_pretrained(str(weights_path), device)
        model = model.to(device)

    device = next(model.parameters()).device
    try:
        s_final, labels = collect_scores(model, args.cmsvd_root, args.fold, device)
    except FileNotFoundError as e:
        print(e)
        print("Generating synthetic demo scores.")
        rng = np.random.default_rng(42)
        s_final = rng.uniform(0.2, 0.95, 200)
        labels = (s_final > 0.5).astype(float)

    if args.mode == "reliability":
        plot_reliability_diagram(s_final, labels,
                                  out_path=str(out_dir / "reliability.png"))
    elif args.mode == "histogram":
        plot_score_histogram(s_final, out_path=str(out_dir / "s_final_hist.png"))


if __name__ == "__main__":
    main()
