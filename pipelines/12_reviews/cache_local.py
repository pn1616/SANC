"""Copy the 128x128 data to the local disk once, so training does not re-read full-size originals from Drive.

Every image goes through exactly the resize that sanc.data.SANCMedicalDataset applies and is stored as
lossless PNG, so the training tensors are bit-identical; --check N compares N random rows.

Usage: python pipelines/12_reviews/cache_local.py --metadata $U --out /content/local128
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

import adaptive_noise  # noqa: F401  (sys.path)
import study as S
from sanc import config as C
from sanc.data import SANCMedicalDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", type=int, default=60)
    args = ap.parse_args()
    df = S.load_metadata(args.metadata)
    df = df[~df["filename"].astype(str).str.endswith(C.CORRUPT_MASK_FILENAME)].reset_index(drop=True)
    out, size = Path(args.out), (C.IMAGE_SIZE, C.IMAGE_SIZE)

    def one(r):
        paths = {}
        for col, mode, how in (("original", "RGB", Image.Resampling.BILINEAR),
                               ("low_light", "RGB", Image.Resampling.BILINEAR),
                               ("mask", "L", Image.Resampling.NEAREST)):
            p = out / col / r["dataset"] / (Path(str(r["filename"])).stem + ".png")
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.open(r[col]).convert(mode).resize(size, how).save(p)
            paths[col] = str(p)
        return paths

    with ThreadPoolExecutor(16) as ex:
        paths = list(ex.map(one, df.to_dict("records")))
    new = df.copy()
    for col in ("original", "low_light", "mask"):
        new[col] = [p[col] for p in paths]
    a, b = SANCMedicalDataset(df), SANCMedicalDataset(new)
    for i in df.sample(min(args.check, len(df)), random_state=0).index:
        for k in ("low_light", "original", "mask"):
            if not torch.equal(a[i][k], b[i][k]):
                raise SystemExit(f"cached {k} differs for row {i} ({df.filename[i]})")
    new.to_csv(out / "unified_metadata.csv", index=False)
    print(f"cached {len(new)} rows, {min(args.check, len(df))} checked bit-identical ->", out / "unified_metadata.csv")


if __name__ == "__main__":
    main()
