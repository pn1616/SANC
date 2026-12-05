"""E1 (Madhav) - one documented low-light degradation for all three datasets.

For every image in the source metadata (default: the original combined
2,300-row metadata on Drive):

  1. load the well-lit ORIGINAL, resize to 128x128 (bilinear) - exactly what the
     data loader does, so input and reference stay pixel-aligned
  2. apply sanc.preprocessing.simulate_low_light:
         I_low = clip((g * x0)^gamma + n),  n ~ N(0, sigma^2),  uint8
     with g, gamma, sigma from the command line (default: the ORIGA settings
     0.40 / 1.5 / 0.01) and a per-image seed derived from (seed, dataset, filename)
  3. save as PNG (lossless) under OUT/<dataset>/<stem>.png

It also carves validation splits for ORIGA and HAM10000 (default 10% of their
training images, seed 42) so model selection no longer uses endoscopy only.

Writes OUT/unified_metadata.csv (columns filename, original, low_light, mask,
dataset, split) and OUT/degradation_report.csv (per-dataset mean low/ref ratio).

Usage (Colab):
    python pipelines/10_controlled_study/degrade_all.py \
        --out /content/unified_lowlight \
        --copy-to "$SANC_ROOT/datasets/unified_lowlight"
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import study as S
from sanc import config as C
from sanc.preprocessing import simulate_low_light


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-metadata", default=None,
                    help="CSV with filename,original,low_light,mask,dataset,split (default: build_combined_df())")
    ap.add_argument("--out", required=True, help="local output folder (write here first)")
    ap.add_argument("--copy-to", default=None, help="final folder (e.g. on Drive); metadata paths point here")
    ap.add_argument("--gain", type=float, default=C.LOW_LIGHT_BRIGHTNESS)
    ap.add_argument("--gamma", type=float, default=C.LOW_LIGHT_GAMMA)
    ap.add_argument("--noise-std", type=float, default=C.LOW_LIGHT_NOISE_STD)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--val-frac", type=float, default=0.10, help="validation fraction for ORIGA/HAM10000 train")
    ap.add_argument("--size", type=int, default=C.IMAGE_SIZE)
    args = ap.parse_args()

    if args.source_metadata:
        src = S.load_metadata(args.source_metadata)
    else:
        from sanc.data import build_combined_df
        src = build_combined_df()
    out = Path(args.out)
    final = Path(args.copy_to) if args.copy_to else out
    print(f"{len(src)} images | gain {args.gain} gamma {args.gamma} noise {args.noise_std} | out {out} -> {final}")

    rows, t0 = [], time.time()
    for i, r in enumerate(src.itertuples(index=False), 1):
        orig = Image.open(r.original).convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
        x0 = np.array(orig)
        rng = np.random.default_rng(S.stable_seed(r.dataset, r.filename, base=args.seed))
        low = simulate_low_light(x0, args.gain, args.gamma, args.noise_std, rng=rng)
        rel = Path(r.dataset) / (Path(str(r.filename)).stem + ".png")
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(low).save(out / rel)
        rows.append(dict(filename=r.filename, original=r.original, low_light=str(final / rel), mask=r.mask,
                         dataset=r.dataset, split=str(r.split).lower(),
                         ratio=float(low.mean()) / max(float(x0.mean()), 1e-6)))
        if i % 250 == 0:
            print(f"  {i}/{len(src)}  ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)

    # validation splits for datasets that had none
    rng = np.random.default_rng(args.seed)
    for d in ["ORIGA", "HAM10000"]:
        idx = df.index[(df["dataset"] == d) & (df["split"] == "train")].to_numpy()
        if len(idx) and not ((df["dataset"] == d) & (df["split"] == "val")).any():
            pick = rng.choice(idx, size=int(round(args.val_frac * len(idx))), replace=False)
            df.loc[pick, "split"] = "val"

    made = sum(1 for _ in out.rglob("*.png"))
    if made != len(df):
        raise SystemExit(f"ERROR: wrote {made} files for {len(df)} rows - check for duplicate stems")
    if args.copy_to:
        shutil.copytree(out, final, dirs_exist_ok=True)
        copied = sum(1 for _ in final.rglob("*.png"))
        if copied < len(df):
            raise SystemExit(f"ERROR: only {copied}/{len(df)} files reached {final}")
    final.mkdir(parents=True, exist_ok=True)

    df[C.COMMON_COLUMNS].to_csv(final / "unified_metadata.csv", index=False)
    rep = df.groupby("dataset")["ratio"].agg(["mean", "std", "min", "max"]).round(4)
    rep.to_csv(final / "degradation_report.csv")
    S.write_json(final / "degradation_config.json", dict(vars(args), **S.env_info()))
    print("\nSplit counts:\n", pd.crosstab(df["dataset"], df["split"]))
    print("\nLow/ref mean-intensity ratio:\n", rep)
    print("\nWrote", final / "unified_metadata.csv")


if __name__ == "__main__":
    main()
