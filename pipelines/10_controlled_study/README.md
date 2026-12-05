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

Until this folder is pushed to a branch of `pn1616/SANC`: download the folder from the project files, upload it to Google Drive as `MyDrive/SANC/study_code/10_controlled_study/`, then open `SANC_controlled_study_colab.ipynb` from there. Section 0 clones the repo and copies the folder in.

## Verified locally

`smoke_test.sh` passes (all scripts, resume, both eta values, stats). `SANCNoise()` matches the repo's `SANCNoiseColoring` exactly (max difference 0.0). Pixel-normalised SANC brings the salient/background local-variance ratio from 1.406 to 0.997 on a 20% salient disc. Nothing has been run on the real data or a GPU yet.
