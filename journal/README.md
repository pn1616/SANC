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
| `train.csv`, `val.csv`, `test.csv` | Image pairs in each group, split by site | Added |
| `loader.py` | Loads matching 10 m and 5 m patches | Added |
| `sr_noise.py` | The five noise types and the high-pass filter, with their checks and plot. Do not edit it once training has started | Added |
| `madhav_noise.ipynb` | Colab notebook that checks the noise and shares the file on Drive | Added |
| `train_base.py` | Trains the first sharpening model, which is then frozen | Added |
| `train_sr.py` | Trains the diffusion model | Added |
| `sample_sr.py` | Produces the final images | Added |
| `sr_common.py` | Shared parts of the three training and sampling scripts; imports `make_noise` and `highpass` from `sr_noise.py` | Added |
| `check_base.py` | Compares the frozen model with bicubic at each validation site | Added |
| `riduvarshini_training.ipynb` | Colab notebook that runs the training and sampling steps in order | Added |
| `metrics_sr.py` | PSNR, SSIM, LPIPS, spectral angle and cutoff error | Added |
| `evaluate_sr.py` | Scores bicubic or saved model outputs, one row per image | Added |
| `stats_sr.py` | Compares the noise types | Added |
| `tables_sr.py` | Makes the paper tables and graphs | Added |

When you add a file, change its status to "Added". Add a row for anything new.

## Data

[SEN2VENµS](https://zenodo.org/records/14603764), downloaded one site at a time.

| Group | Sites | Pairs |
|---|---|---|
| Training | NARYN, ANJI, ALSACE, ESGISB-1, KUDALIAR, MAD-AMBO, ATTO | 9,191 |
| Validation | ESTUAMAR, ES-LTERA, LERIDA-1, SUDOUE-6 | 950 |
| Test | FR-LQ1, BENGA, JAM2018 | 744 |

- Sites in different groups are at least 237 km apart. ES-LTERA, LERIDA-1 and SUDOUE-6 are neighbours, so they stay together.
- Pairs with an estimated shift above 1 pixel (5 m) between the two images were removed from every site before training. The estimate is in the `shift_px` column.
- At most 1,500 pairs per training site and 250 per validation or test site, chosen at random with seed 42.
- Don't score the test sites before the full runs.

To load the images, copy the data folder from Drive to `/content/data` in Colab, then:

```python
from loader import make_loader
dl = make_loader("/content/data", "train", batch_size=8, seed=42)
```

Each batch has `lr_up` (10 m image enlarged by bicubic), `hr` (real 5 m image), `site` and `patch_id`.
Values are reflectance in R, G, B order. Use `"sample"` instead of `"train"` for the 50-pair sample.

## Evaluation

```
python evaluate_sr.py --data /content/data --split val --bicubic --pred OUTPUTS/*_val.npy --out RESULTS
python stats_sr.py RESULTS/scores_*_val.csv --out RESULTS/stats_val
python tables_sr.py RESULTS/stats_val
```

- Model outputs are `.npy` files of reflectance, shape `(N, 3, 128, 128)`, in the same order as the split CSV.
- File names: `sr_<noise>_s<seed>_<split>.npy`, or `base_<split>.npy` for the frozen model. Noise names: `white`, `asanc`, `shuffled`, `global`, `reversed`.
- The error above and below the cutoff uses `highpass(x)` from `sr_noise.py`, so keep that file next to the scripts.
- The test split is locked. `--final-test` unlocks it for the full runs.

Bicubic on the 950 validation pairs: PSNR 43.18 dB, SSIM 0.8767, LPIPS 0.0984, spectral angle 3.49 degrees.

## Earlier code to start from

- Noise: [`adaptive_noise.py`](../pipelines/12_reviews/adaptive_noise.py)
- Training: [`train_arm_v2.py`](../pipelines/12_reviews/train_arm_v2.py)
- Metrics: [`metrics_v2.py`](../pipelines/12_reviews/metrics_v2.py)
- Statistics: [`stats_v2.py`](../pipelines/12_reviews/stats_v2.py)
