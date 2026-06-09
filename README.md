# PGCF

**Structural Verification for Occlusion-Robust RGB–Thermal Human Detection
in Defense Surveillance via Part-Graph Consistency and Evidential Fusion**

> Suneel J S · Dileep M R
> NITTE Meenakshi Institute of Technology / VTU Research Centre, Bengaluru, India
> *International Journal of Intelligent Engineering and Systems (IJIES), 2026*

---

## Overview

RGB-thermal pedestrian detectors achieve strong performance on standard benchmarks
but fail under partial occlusion. **PGCF** is a post-detection structural
verification framework that augments *any* RGB-T detector with anatomical reasoning.

PGCF integrates three components:

1. **KCL** (Kinematic Constraint Likelihood) — pairwise Gaussian plausibility
   scoring over anatomical kinematic edges
2. **GTC** (Graph Transformer Consistency) — multi-head attention restricted to
   anatomically valid edges for global structural coherence
3. **Evidential Fusion** — Dirichlet-parameterized verification score with
   tractable uncertainty mass

PGCF is **post-hoc**: mAP@0.5 is computed on the unfiltered candidate list
and is fully preserved.

---

## Key Results (Table 3)

Evaluated on CMSVD, 27,114 instances, 5-fold CV:

| Method | SVA ↑ | SFPRR ↑ | ECE ↓ | Brier ↓ | FPS |
|---|---|---|---|---|---|
| Detector Only | 0.8124±0.0112 | 0.9213±0.0089 | 0.0875±0.0067 | 0.0618±0.0045 | 75.8 |
| TSDC | 0.8234±0.0098 | 0.9287±0.0076 | 0.0623±0.0052 | 0.0512±0.0038 | 75.8 |
| PBSV | 0.8567±0.0134 | 0.9534±0.0091 | 0.0512±0.0048 | 0.0423±0.0041 | 37.9 |
| SSF | 0.8823±0.0102 | 0.9756±0.0068 | 0.0398±0.0039 | 0.0287±0.0033 | 64.5 |
| **PGCF (Ours)** | **0.9049±0.0052** | **0.9967±0.0010** | **0.0283±0.0011** | **0.0150±0.0007** | **62.9** |

mAP@0.5 = 0.9747 preserved across all methods.
Operating time: 2.7 ms per-detection overhead, 62.9 FPS end-to-end on RTX 3090.

---

## CMSVD Dataset

Custom Multispectral Structural Verification Dataset — structurally re-labeled
KAIST + LLVIP with 6-part anatomical annotations per person.

| Metric | Value |
|---|---|
| Images | 8,535 |
| Human instances | 27,114 |
| Annotated parts | 112,932 |
| Parts/instance (avg) | 4.17 |
| Folds | 5-fold CV |

Build from KAIST + LLVIP:
```bash
python scripts/build_cmsvd.py --kaist data/kaist --llvip data/llvip --output data/cmsvd
```

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/PGCF.git
cd PGCF
pip install -r requirements.txt
pip install -e .
```

---

## Training

```bash
python -m pgcf.train --config configs/train_config.yaml
```

---

## Evaluation

```bash
python scripts/evaluate.py \
  --config configs/eval_config.yaml \
  --cmsvd_root data/cmsvd \
  --weights_dir weights
```

---

## Run Tests

```bash
pytest tests/ -v
```

---

## Citation

```bibtex
@article{suneel2026pgcf,
  title   = {Structural Verification for Occlusion-Robust {RGB-Thermal} Human
             Detection in Defense Surveillance via Part-Graph Consistency
             and Evidential Fusion},
  author  = {Suneel, J S and Dileep, M R},
  journal = {International Journal of Intelligent Engineering and Systems},
  year    = {2026},
}
```

---

## Metrics

| Metric | Definition |
|---|---|
| **SVA** | (TP_verified + FP_rejected) / N_total |
| **SFPRR** | FP_rejected / FP_total |
| **ECE** | Expected Calibration Error of S_final |
| **Brier** | Mean squared error of verification probability |
| **mAP@0.5** | Detection AP (unmodified — PGCF preserves it) |

---

## License

MIT — see [LICENSE](LICENSE).
