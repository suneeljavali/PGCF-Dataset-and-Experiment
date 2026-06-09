# Pretrained Weights

Pretrained PGCF weights (one per fold) will be available at:
Zenodo: DOI 10.5281/zenodo.[PENDING]

## Loading

```python
from pgcf import PGCF
model = PGCF.from_pretrained("weights/fold_1/best.pth")
```

## Training your own

```bash
python -m pgcf.train --config configs/train_config.yaml
```

Expected training time: ~14 hours for all 5 folds on RTX 3090.
