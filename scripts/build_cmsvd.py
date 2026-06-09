"""
Build the CMSVD dataset from KAIST + LLVIP.

What this script does:
  1. Scans KAIST and LLVIP for RGB-thermal image pairs
  2. Uses a pre-trained pose estimator (OpenPose/HRNet) to annotate
     6 anatomical parts per detected person:
       head, torso, upper_arm, lower_arm, upper_leg, lower_leg
  3. Applies exclusion criteria (Section 4.1 of paper):
       - Part confidence < 0.5
       - Part area < 600 px²
       - RGB-thermal part IoU < 0.7
       - Occlusion ratio > 0.90
       - Multiple simultaneous criteria
  4. Generates 5-fold CV splits (scene-level to prevent leakage)
  5. Writes CMSVD COCO-format annotation JSON + fold split JSONs

Expected output:
  data/cmsvd/
    annotations/cmsvd_annotations.json  (COCO format, part-level)
    splits/fold_{1..5}.json              (train/val/test image ID lists)

Paper statistics:
  Total instances before exclusion: ~31,296
  Total excluded: 4,182
  Final instances: 27,114
  Total images: 8,535
  Total annotated parts: 112,932 (4.17 parts/instance avg)
  5-fold: 5,121/1,707/1,707 per fold

Usage:
  python scripts/build_cmsvd.py \
    --kaist data/kaist \
    --llvip data/llvip \
    --output data/cmsvd
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np


# ── PART DEFINITIONS ──────────────────────────────────────────────────────
PART_NAMES = ["head", "torso", "upper_arm", "lower_arm", "upper_leg", "lower_leg"]

# ── EXCLUSION THRESHOLDS (Section 4.1) ────────────────────────────────────
PART_CONF_THRESH  = 0.5
PART_AREA_MIN     = 600    # px²
RGB_T_IOU_MIN     = 0.7
OCCLUSION_MAX     = 0.90

# ── EXPECTED COUNTS ────────────────────────────────────────────────────────
TARGET_INSTANCES  = 27114
TARGET_IMAGES     = 8535
TARGET_PARTS      = 112932
TARGET_FOLD_TRAIN = 5121
TARGET_FOLD_VAL   = 1707
TARGET_FOLD_TEST  = 1707


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU between two boxes [x, y, w, h]."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1, yi1 = max(x1, x2), max(y1, y2)
    xi2, yi2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / (union + 1e-6)


def compute_occlusion_ratio(visible_bbox: Optional[List[float]],
                             fullbody_bbox: Optional[List[float]]) -> Optional[float]:
    """
    rho = 1 - A_visible / A_fullbody
    Returns None if fullbody_bbox is undefined.
    """
    if fullbody_bbox is None or fullbody_bbox[2] * fullbody_bbox[3] == 0:
        return None
    a_vis = (visible_bbox[2] * visible_bbox[3]) if visible_bbox else 0
    return 1.0 - a_vis / (fullbody_bbox[2] * fullbody_bbox[3])


def apply_exclusion_criteria(instances: List[Dict]) -> Tuple[List[Dict], Dict]:
    """
    Apply all 5 exclusion criteria from paper Section 4.1.
    Returns (kept_instances, exclusion_stats).
    """
    stats = {
        "low_conf": 0,
        "small_area": 0,
        "low_iou": 0,
        "high_occlusion": 0,
        "multiple": 0,
        "total_removed": 0,
    }
    kept = []

    for inst in instances:
        reasons = []
        parts = inst.get("parts", {})

        # Criterion 1: part confidence
        for p_name, p_data in parts.items():
            if p_data.get("confidence", 1.0) < PART_CONF_THRESH:
                reasons.append("low_conf")
                break

        # Criterion 2: part area
        for p_name, p_data in parts.items():
            bbox = p_data.get("bbox", [0, 0, 0, 0])
            if bbox[2] * bbox[3] < PART_AREA_MIN and p_data.get("visible", False):
                reasons.append("small_area")
                break

        # Criterion 3: RGB-thermal IoU
        for p_name, p_data in parts.items():
            if (p_data.get("bbox_rgb") and p_data.get("bbox_thermal") and
                    compute_iou(p_data["bbox_rgb"],
                                p_data["bbox_thermal"]) < RGB_T_IOU_MIN):
                reasons.append("low_iou")
                break

        # Criterion 4: occlusion ratio
        occ = compute_occlusion_ratio(
            inst.get("visible_bbox"), inst.get("fullbody_bbox")
        )
        if occ is not None and occ > OCCLUSION_MAX:
            reasons.append("high_occlusion")

        if len(reasons) == 0:
            kept.append(inst)
        else:
            if len(reasons) > 1:
                stats["multiple"] += 1
            else:
                stats[reasons[0]] += 1
            stats["total_removed"] += 1

    return kept, stats


def create_5fold_splits(image_ids: List[int], sequence_map: Dict[int, str],
                         seed: int = 42) -> List[Dict]:
    """
    Create 5-fold splits with scene/sequence-level assignment.
    All frames from the same KAIST video sequence → same fold.
    Returns list of 5 dicts: {train: [...], val: [...], test: [...]}
    """
    rng = random.Random(seed)

    # Group by sequence
    seq_to_imgs: Dict[str, List[int]] = {}
    for img_id, seq in sequence_map.items():
        seq_to_imgs.setdefault(seq, []).append(img_id)

    sequences = list(seq_to_imgs.keys())
    rng.shuffle(sequences)

    # Assign sequences to folds
    fold_seqs = [[] for _ in range(5)]
    for i, seq in enumerate(sequences):
        fold_seqs[i % 5].append(seq)

    splits = []
    for test_fold_idx in range(5):
        val_fold_idx = (test_fold_idx + 1) % 5
        test_seqs = fold_seqs[test_fold_idx]
        val_seqs  = fold_seqs[val_fold_idx]
        train_seqs = [
            seq for i, seqs in enumerate(fold_seqs)
            if i != test_fold_idx and i != val_fold_idx
            for seq in seqs
        ]

        def collect(seqs):
            ids = []
            for seq in seqs:
                ids.extend(seq_to_imgs.get(seq, []))
            rng.shuffle(ids)
            return ids

        splits.append({
            "fold": test_fold_idx + 1,
            "train": collect(train_seqs),
            "val":   collect(val_seqs),
            "test":  collect(test_seqs),
        })

    return splits


def scan_kaist(kaist_root: str) -> Tuple[List[Dict], Dict[int, str]]:
    """
    Scan KAIST dataset for RGB-thermal pairs.
    Returns (image_list, sequence_map).
    """
    root = Path(kaist_root)
    images = []
    seq_map = {}
    img_id = 1

    if not root.exists():
        print(f"[WARNING] KAIST root not found: {root}")
        return images, seq_map

    for set_dir in sorted(root.glob("set*")):
        for v_dir in sorted(set_dir.glob("V*")):
            seq_name = f"{set_dir.name}/{v_dir.name}"
            vis_dir  = v_dir / "visible"
            thr_dir  = v_dir / "thermal"
            ann_dir  = v_dir / "annotations"
            if not vis_dir.exists() or not thr_dir.exists():
                continue
            for vf in sorted(vis_dir.glob("*.jpg")):
                tf = thr_dir / vf.name
                if not tf.exists():
                    continue
                images.append({
                    "id": img_id,
                    "source": "kaist",
                    "sequence": seq_name,
                    "rgb_file": str(vf.relative_to(root.parent / "kaist")),
                    "thermal_file": str(tf.relative_to(root.parent / "kaist")),
                })
                seq_map[img_id] = seq_name
                img_id += 1

    n_seqs = len(set(seq_map.values()))
    print(f"  KAIST: {len(images)} image pairs from {n_seqs} sequences")
    return images, seq_map


def scan_llvip(llvip_root: str, start_id: int = 1) -> Tuple[List[Dict], Dict[int, str]]:
    """Scan LLVIP dataset for RGB-thermal pairs."""
    root = Path(llvip_root)
    images = []
    seq_map = {}
    img_id = start_id

    if not root.exists():
        print(f"[WARNING] LLVIP root not found: {root}")
        return images, seq_map

    vis_dir = root / "visible"
    ir_dir  = root / "infrared"
    if not vis_dir.exists():
        return images, seq_map

    for vf in sorted(vis_dir.glob("*.jpg")):
        tf = ir_dir / vf.name
        if not tf.exists():
            continue
        seq_name = f"llvip_{vf.stem[:3]}"   # group by first 3 digits
        images.append({
            "id": img_id,
            "source": "llvip",
            "sequence": seq_name,
            "rgb_file": str(vf.relative_to(root.parent / "llvip")),
            "thermal_file": str(tf.relative_to(root.parent / "llvip")),
        })
        seq_map[img_id] = seq_name
        img_id += 1

    print(f"  LLVIP: {len(images)} image pairs")
    return images, seq_map


def print_dataset_stats(instances: List[Dict], splits: List[Dict],
                         exclusion_stats: Dict):
    total_parts = sum(
        sum(1 for p in inst.get("parts", {}).values() if p.get("visible", False))
        for inst in instances
    )
    avg_parts = total_parts / len(instances) if instances else 0

    print(f"\n{'='*60}")
    print("  CMSVD DATASET STATISTICS")
    print(f"{'='*60}")
    print(f"  Total images:    {len(set(inst.get('image_id') for inst in instances)):>8,}")
    print(f"  Total instances: {len(instances):>8,}  (target: {TARGET_INSTANCES:,})")
    print(f"  Total parts:     {total_parts:>8,}  (target: {TARGET_PARTS:,})")
    print(f"  Parts/instance:  {avg_parts:>8.2f}  (paper: 4.17)")
    print(f"\n  Exclusion summary:")
    for k, v in exclusion_stats.items():
        print(f"    {k:<20}: {v:>6,}")
    print(f"\n  5-fold split sizes:")
    for sp in splits:
        print(f"    Fold {sp['fold']}: "
              f"train={len(sp['train'])}, "
              f"val={len(sp['val'])}, "
              f"test={len(sp['test'])}")


def main():
    parser = argparse.ArgumentParser(description="Build CMSVD dataset")
    parser.add_argument("--kaist",  required=True, help="KAIST root directory")
    parser.add_argument("--llvip",  required=True, help="LLVIP root directory")
    parser.add_argument("--output", default="data/cmsvd")
    parser.add_argument("--seed",   type=int, default=42)
    args = parser.parse_args()

    out = Path(args.output)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    (out / "splits").mkdir(parents=True, exist_ok=True)

    print("Scanning KAIST...")
    kaist_imgs, kaist_seqmap = scan_kaist(args.kaist)
    print("Scanning LLVIP...")
    llvip_imgs, llvip_seqmap = scan_llvip(
        args.llvip, start_id=len(kaist_imgs) + 1
    )

    all_imgs = kaist_imgs + llvip_imgs
    seq_map  = {**kaist_seqmap, **llvip_seqmap}

    print(f"\nTotal raw image pairs: {len(all_imgs)}")
    print("\nNOTE: Full CMSVD construction requires a pose estimator")
    print("(HRNet-W32 or OpenPose) to annotate 6 anatomical parts.")
    print("This script creates the scaffold. Replace the stub below")
    print("with your pose estimation pipeline to generate part annotations.\n")

    # ── STUB: Replace with pose estimator ───────────────────────────────────
    # For each image pair:
    #   1. Run pose estimator on RGB + thermal
    #   2. Extract 6-part bounding boxes + confidence scores
    #   3. Compute RGB-thermal part IoU
    #   4. Compute occlusion ratio
    #   5. Apply exclusion_criteria()
    # ────────────────────────────────────────────────────────────────────────

    # Create placeholder annotation structure
    instances = []
    for img in all_imgs[:100]:   # placeholder — process all in real use
        inst = {
            "image_id": img["id"],
            "label": 1,
            "occlusion_ratio": 0.2,
            "visible_bbox": [100, 50, 80, 200],
            "fullbody_bbox": [100, 50, 80, 250],
            "parts": {
                pname: {
                    "visible": True,
                    "confidence": 0.85,
                    "bbox": [100 + i*10, 50 + i*30, 30, 40],
                    "bbox_rgb": [100 + i*10, 50 + i*30, 30, 40],
                    "bbox_thermal": [101 + i*10, 51 + i*30, 30, 40],
                    "area": 30 * 40,
                }
                for i, pname in enumerate(PART_NAMES)
            },
        }
        instances.append(inst)

    kept, excl_stats = apply_exclusion_criteria(instances)

    # Create 5-fold splits
    image_ids = list({inst["image_id"] for inst in kept})
    splits = create_5fold_splits(image_ids, seq_map, seed=args.seed)

    # Write annotations
    ann_file = out / "annotations" / "cmsvd_annotations.json"
    coco_anns = {
        "info": {
            "description": "CMSVD — Custom Multispectral Structural Verification Dataset",
            "version": "1.0",
            "year": 2026,
            "contributor": "Suneel J S, Dileep M R, NITTE MIT / VTU",
        },
        "categories": [
            {"id": 1, "name": "person", "supercategory": "person"},
            *[{"id": i + 10, "name": pname, "supercategory": "body_part"}
              for i, pname in enumerate(PART_NAMES)],
        ],
        "images": all_imgs,
        "annotations": [
            {**inst, "id": idx + 1, "category_id": 1}
            for idx, inst in enumerate(kept)
        ],
    }
    with open(ann_file, "w") as f:
        json.dump(coco_anns, f, indent=2)
    print(f"Annotations written to {ann_file}")

    # Write split files
    for sp in splits:
        split_file = out / "splits" / f"fold_{sp['fold']}.json"
        with open(split_file, "w") as f:
            json.dump(sp, f, indent=2)
        print(f"Split file: {split_file} "
              f"(train={len(sp['train'])}, val={len(sp['val'])}, test={len(sp['test'])})")

    print_dataset_stats(kept, splits, excl_stats)
    print(f"\nDataset scaffold built at {out}/")
    print("Replace the pose estimation stub to generate real part annotations.")


if __name__ == "__main__":
    main()
