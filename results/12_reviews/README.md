# Results of pipeline 12 (December 2026)

All models here use the saliency and SegNL networks retrained on 27 December 2026. Do not compare them with
`results/10_controlled_study/`, which used the earlier networks.

| Path | Content |
|---|---|
| `rev/rebuilt/v3_rev_<noise>_128_T1000_s<seed>.csv` | one row per test image (409), one file per model; `_xaug` = trained on varied darkness |
| `rev/rebuilt/v3_classical.csv`, `v3_zerodce_*.csv` | baselines on the same images |
| `rev/real/real_{plain,matched,xaug}_{endo4ie,capsule}.csv` | images from outside the training data (266 Endo4IE, 13 Kvasir-Capsule frames, at most 5 per video) |
| `rev/final_val_mse.csv` | validation loss after the last epoch |
| `rev/rev_paired.csv`, `rev/rev_summary.csv` | statistics written by `paper_tables.py` |

White, SANC and A-SANC have seeds 42-46, all other noise types 42-44. No finished run was left out. No colouring reliably
beats white noise: PSNR +0.18 dB [-8.57, +8.93] for SANC and +0.76 dB [-4.20, +5.71] for A-SANC (95% interval over images and seeds).
