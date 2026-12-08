# Part 1 — Dataset and Preparation (Member 1)

Re-run everything from the repo root:

```bash
python data_prep/prepare_data.py            # uses syarah_2026_raw.csv
```

## Outputs (`data_prep/output/`)

| File | What it is |
|---|---|
| `X_train.csv`, `X_val.csv`, `X_test.csv` | Encoded + scaled feature matrices (111 features) |
| `y_train.csv`, `y_val.csv`, `y_test.csv` | Target: price in SAR (not scaled) |
| `dataset.npz` | Same arrays for `np.load`, plus `feature_names` |
| `cars_clean.csv` | Human-readable cleaned table with a `Split` column — use for EDA plots |
| `preprocessing_meta.json` | Scaler mean/std, reference levels, mappings — needed to encode a new listing for the demo |
| `cleaning_log.txt` | Every cleaning step and the clean-data checks |

Split: 70/15/15 (1,498 / 321 / 322), stratified on price quintiles, seed 42.
Scaler and Luxury_Score weights are fitted on the training set only.

```python
import numpy as np
d = np.load("data_prep/output/dataset.npz", allow_pickle=True)
X_train, y_train = d["X_train"], d["y_train"]
```
