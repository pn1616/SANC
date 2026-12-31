"""Score bicubic or saved model outputs. One CSV row per image.

    python evaluate_sr.py --data /content/data --split sample --bicubic --out RESULTS
    python evaluate_sr.py --data /content/data --split val --pred OUTPUTS/sr_white_s42_val.npy --out RESULTS

A prediction file holds reflectance, shape (N,3,128,128), in R,G,B order, with the images in the same
order as <split>.csv (the order make_loader gives for val, test and sample).
Its name must be sr_<noise>_s<seed>_<split>.npy, or base_<split>.npy for the frozen model.
The test sites stay locked until the full runs: --final-test unlocks them.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from loader import make_loader
from metrics_sr import METRICS, find_highpass, make_lpips, score


def parse_name(path, split):
    stem = Path(path).stem
    if not stem.endswith("_" + split):
        raise SystemExit(f"{stem}: the name must end in _{split}")
    stem = stem[: -len(split) - 1]
    if stem == "base":
        return "base", -1
    m = re.fullmatch(r"sr_([a-z0-9]+)_s(\d+)", stem)
    if not m:
        raise SystemExit(f"{stem}: expected sr_<noise>_s<seed>_{split}.npy or base_{split}.npy")
    return m.group(1), int(m.group(2))


def evaluate(data, split, pred=None, lpips_fn=None, highpass=None, device="cpu", batch_size=16):
    """pred=None scores bicubic."""
    dl = make_loader(data, split, batch_size=batch_size, num_workers=0)
    arr = None
    if pred is not None:
        arr = np.load(pred, mmap_mode="r")
        want = (len(dl.dataset), 3, 128, 128)
        if arr.shape != want:
            raise SystemExit(f"{Path(pred).name}: shape {arr.shape}, expected {want}")
    rows, k = [], 0
    for b in dl:
        n = len(b["site"])
        out = b["lr_up"] if arr is None else torch.from_numpy(np.array(arr[k:k + n], dtype=np.float32))
        k += n
        m = score(out.to(device), b["hr"].to(device), lpips_fn, highpass)
        rows += [dict(site=b["site"][i], patch_id=b["patch_id"][i], **{c: float(v[i]) for c, v in m.items()})
                 for i in range(n)]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True, choices=["sample", "val", "test"])
    ap.add_argument("--bicubic", action="store_true")
    ap.add_argument("--pred", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--final-test", action="store_true")
    a = ap.parse_args()
    if a.split == "test" and not a.final_test:
        raise SystemExit("The test sites are locked until the full runs. Use --split val.")
    if not a.bicubic and not a.pred:
        raise SystemExit("Give --bicubic, --pred FILE.npy, or both.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_fn = None if a.no_lpips else make_lpips(device)
    highpass = find_highpass()
    if highpass is None:
        print("sr_noise.highpass not found: ERR_high and ERR_low are left out for now")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    jobs = ([("bicubic", -1, None)] if a.bicubic else []) + [(*parse_name(p, a.split), p) for p in a.pred]
    for method, seed, pred in jobs:
        df = evaluate(a.data, a.split, pred, lpips_fn, highpass, device)
        df.insert(0, "method", method)
        df.insert(1, "seed", seed)
        df.insert(2, "split", a.split)
        name = method if seed < 0 else f"sr_{method}_s{seed}"
        df.to_csv(out / f"scores_{name}_{a.split}.csv", index=False)
        cols = [c for c in METRICS if c in df]
        table = df.groupby("site")[cols].mean()
        table.loc["All images"] = df[cols].mean()
        print(f"\n{name}, {a.split}, {len(df)} images")
        print(table.round(4).to_string())
        print("saved", out / f"scores_{name}_{a.split}.csv")


if __name__ == "__main__":
    main()
