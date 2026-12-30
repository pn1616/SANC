# SANC journal extension

Starting point for all new work on the journal paper: Sentinel-2 super-resolution (10 m to 5 m) with structure-adaptive noise.
The earlier medical-image work stays in the other folders of this repository.

## Where things go

| Place | What belongs there |
|---|---|
| This folder (`journal/`) | Code, the split CSV files, small result tables, figures |
| Google Drive, `sanc_journal` | Images, the 50-pair sample, model checkpoints, large outputs |

Keep images, `.npy` files and checkpoints out of Git. This repository is public, so don't add the Drive link or anything private here.

## Files

| File | Purpose | Status |
|---|---|---|
| `train.csv`, `val.csv`, `test.csv` | Image pairs in each group, split by site | Planned |
| `loader.py` | Loads matching 10 m and 5 m patches | Planned |
| `sr_noise.py` | The five noise types | Planned |
| `train_base.py` | Trains the first sharpening model, which is then frozen | Planned |
| `train_sr.py` | Trains the diffusion model | Planned |
| `sample_sr.py` | Produces the final images | Planned |
| `evaluate_sr.py` | Scores the images, one row per image | Planned |
| `stats_sr.py` | Compares the noise types | Planned |

When you add a file, change its status to "Added". Add a row for anything new.

## Data

[SEN2VENµS](https://zenodo.org/records/14603764), downloaded one site at a time.

## Earlier code to start from

- Noise: [`adaptive_noise.py`](../pipelines/12_reviews/adaptive_noise.py)
- Training: [`train_arm_v2.py`](../pipelines/12_reviews/train_arm_v2.py)
- Metrics: [`metrics_v2.py`](../pipelines/12_reviews/metrics_v2.py)
- Statistics: [`stats_v2.py`](../pipelines/12_reviews/stats_v2.py)
