# PGCF — Data

## CMSVD: Custom Multispectral Structural Verification Dataset

CMSVD is a structurally re-labeled version of KAIST and LLVIP with
part-level anatomical annotations for 27,114 human instances.

### Statistics

| Metric | Value |
|---|---|
| Total images | 8,535 |
| Human instances | 27,114 |
| Annotated parts | 112,932 |
| Parts per instance (avg) | 4.17 |
| Sources | KAIST + LLVIP |
| Exclusion criteria applied | 5 (see below) |
| Instances excluded | 4,182 |
| Folds | 5-fold CV |
| Train / Val / Test per fold | 5,121 / 1,707 / 1,707 |

### Anatomical Parts (6 per instance)

head · torso · upper_arm · lower_arm · upper_leg · lower_leg

### Exclusion Criteria (Section 4.1)

| Criterion | Threshold | Instances removed |
|---|---|---|
| Part confidence | < 0.5 | 1,234 |
| Part area | < 600 px² | 891 |
| RGB-thermal part IoU | < 0.7 | 743 |
| Occlusion ratio | > 0.90 | 812 |
| Multiple simultaneous | — | 502 |
| **Total** | | **4,182** |

### Building CMSVD

```bash
# 1. Download KAIST (https://soonminhwang.github.io/rgbt-ped-detection/)
#    Use corrected annotations: Liu et al. arXiv:1611.02644, 2016
# 2. Download LLVIP (https://bupt-ai-cz.github.io/LLVIP/)
# 3. Run dataset builder
python scripts/build_cmsvd.py \
  --kaist data/kaist \
  --llvip data/llvip \
  --output data/cmsvd
```

### Occlusion Ratio

ρ = 1 − A_visible / A_fullbody

Computed over 18,960 of 27,114 instances (the remaining 8,154 lack
a valid full-body bounding box in original KAIST/LLVIP annotations).

### Annotation Format

COCO-format JSON with extended part annotations:

```json
{
  "image_id": 1234,
  "label": 1,
  "occlusion_ratio": 0.23,
  "parts": {
    "head":       {"visible": true, "confidence": 0.91, "bbox": [x,y,w,h]},
    "torso":      {"visible": true, "confidence": 0.88, "bbox": [x,y,w,h]},
    "upper_arm":  {"visible": true, "confidence": 0.74, "bbox": [x,y,w,h]},
    "lower_arm":  {"visible": false},
    "upper_leg":  {"visible": true, "confidence": 0.82, "bbox": [x,y,w,h]},
    "lower_leg":  {"visible": false}
  }
}
```
