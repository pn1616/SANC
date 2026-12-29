# Pipeline 12: review round (December 2026)

A-SANC, the extra metrics and statistics, and the experiments the reviewers asked for.
Pipelines 01-10 and `sanc/` are only imported.

| New or changed | What it does |
|---|---|
| `adaptive_noise.py` | One A-SANC variant per removed cue (`asanc_img` = no saliency, `asanc_nograd`, `asanc_noedge`, `asanc_nocomp`), `asanc_nogate`, and `powerlaw` (global power-law noise, Scimeca et al. 2025, exponent -0.04) |
| `train_arm_v2.py --exposure-aug` | Draws gain in [0.3, 1] and gamma in [1, 2] per training image instead of 0.40 / 1.5 |
| `run_queue.py` | Trains and scores a list of models; resumes after a disconnect; one CSV per model |
| `cache_local.py` | Local copy of the 128x128 data, checked bit-identical to what the loader produced before |
| `real_eval/run_real.py --match-exposure 0.084` | Rescales each real input to the mean brightness of the training inputs |
| `real_eval/run_real.py --per-video 5` | At most 5 capsule frames per video |
| `smoke_test.sh` | Runs everything on tiny synthetic images (CPU) |

Everything else (network, schedule, optimiser, 30 epochs, sampler, metrics) is the same for all noise types.

## Run

```bash
# models + scores (GPU; about 33 minutes per model on a T4). M = networks, MR = output models, RR = CSV folder, U = metadata CSV
export U=... M=... MR=... RR=...
python pipelines/12_reviews/run_queue.py white:42 sanc:42 asanc:42 asanc_nogate:42

# tables, numbers and forest plot of the paper from the CSV files (CPU, about a minute)
cd results/12_reviews && python ../../pipelines/12_reviews/paper_tables.py
```

An unfinished model restarts from epoch 1 after a disconnect, so its random stream matches an uninterrupted run.
`example_figure.py` draws the example-image figure. The per-image results are in `results/12_reviews/`.
