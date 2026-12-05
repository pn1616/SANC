# Pipeline 10 — controlled SANC study (48-hour plan)

New code for the matched experiment that the methodology audit asked for. The original pipelines 01–09 are untouched.

| File | Experiment | Owner | What it does |
|---|---|---|---|
| `study.py` | — | — | Shared code: white / blue / SANC / pixel-normalised SANC noise, sampler from pure noise with coloured injection (eta), exposure-normalised metrics, boundary F1, fitted gain, CLAHE |
| `e0_start_state.py` | E0 | Riduvarshini | Existing checkpoint, four start states (low-light, zeros, fitted gain, oracle) + classical baselines on all 409 test images |
| `degrade_all.py` | E1 | Madhav | One documented degradation (gain 0.40, gamma 1.5, sigma 0.01) on all datasets at 128×128; ORIGA/HAM validation splits |
| `train_segmenter.py` | E2, E3 | Madhav | Saliency U-Net on low-light inputs, or SegNL on well-lit references |
| `train_arm.py` | E4 | Meghna, Pavithra | One noise arm × one seed, T = 1000, resumes after disconnects |
| `evaluate.py` | E5 | Riduvarshini | Samples every model (eta 0 and 1) and scores every method per image |
| `stats.py` | E5 | Riduvarshini | Paired bootstrap CIs (stratified by dataset), Wilcoxon + Holm, seed spread, LaTeX tables |
| `smoke_test.sh` | — | anyone | Runs every script on tiny synthetic images (CPU, ~3–5 min) |
| `SANC_controlled_study_colab.ipynb` | all | all | Run book: Section 0 for everyone, then one section per person |

## Getting the code into Colab

Open `SANC_controlled_study_colab.ipynb` from GitHub (or upload it to Colab) and run Section 0. It finds your SANC folder on Drive (`MyDrive/SANC`, or a folder such as `MyDrive/SANC pavithra`), sets `SANC_ROOT` to it, clones this repo and checks out the branch named in `BRANCH`.

### Drive folder not named `SANC`

Metadata CSVs (e.g. `unified_metadata.csv`) store absolute paths like `/content/drive/MyDrive/SANC/datasets/...`. When such a file does not exist, `study.load_metadata` looks for the same file under `$SANC_ROOT/datasets/...` instead. Only the location of each file changes, so results are identical. Outside Colab, set `SANC_ROOT` yourself: `export SANC_ROOT="/path/to/SANC"`.

## How the results in `SANC/results/study/` were produced

Frozen settings (do not change if you want to reproduce the paper numbers): degradation gain 0.40, gamma 1.5, sigma 0.01 at 128×128; T = 1000; 30 epochs; training seeds 42, 43, 44; noise arms `white`, `sanc`, `sanc_norm`; sampling with 50 steps, eta 0 and 1, sample seed 0. All commands are the cells of `SANC_controlled_study_colab.ipynb`.

| Output | Produced by |
|---|---|
| `e0/` (`e0_per_image.csv`, `e0_summary.csv`) | Section 1: `e0_start_state.py --out "$R/e0"` on the original checkpoints `best_unet_saliency.pth` + `reverse_diffusion_model.pth` |
| `$SANC_ROOT/datasets/unified_lowlight/` | Section 2: `degrade_all.py`, then `train_segmenter.py` for `saliency_unified.pth` (low-light input) and `segnl.pth` (well-lit input), 20 epochs each |
| `models/study/rev_{noise}_T1000_s{seed}.pth` | Section 3b: `train_arm.py --noise {white,sanc,sanc_norm} --seed {42,43,44} --epochs 30 --T 1000` |
| `e5_seed{42,43,44}.csv` | Section 4: `evaluate.py --eta 0 1 --steps 50`, `--classical` only for seed 42 |
| `final_*` (`_summary.csv`, `_paired.csv`, `_tables.tex`) | `stats.py "$R"/e5_seed*.csv --ref "White noise (eta=0)" --prefix "$R/final"` |
| `final_eta1_*` | same, with `--ref "White noise (eta=1)" --prefix "$R/final_eta1"` |

Every number in the paper must come from these CSVs. The `final_eta1_*` command is reconstructed from the file names and the method labels written by `evaluate.py`; check it against the files on Drive if in doubt.

## Verified locally

`smoke_test.sh` passes (all scripts, resume, both eta values, stats). `SANCNoise()` matches the repo's `SANCNoiseColoring` exactly (max difference 0.0). Pixel-normalised SANC brings the salient/background local-variance ratio from 1.406 to 0.997 on a 20% salient disc. The final runs above were done on Colab T4 GPUs with this code.
