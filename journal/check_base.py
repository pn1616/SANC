"""Why is the frozen model not clearly better than bicubic? Validation (or sample) images only; trains nothing.

    python check_base.py --data /content/data --models MODELS_DIR

For the best and the last checkpoint it reports the PSNR as trained, and again with the broad colour part of the
correction removed (keep_colour = blur sigma in 5 m pixels; 'inf' removes only the mean of each band).
RMSE is split into the broad part (Gaussian blur, sigma 8 pixels) and the detail that is left.
Saves base_check.csv in the models folder.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

import sr_common as K
from loader import make_loader
from train_base import blur, psnr

SIGMAS = (0, float("inf"), 16, 8, 4, 2)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--split", default="val", choices=("val", "sample"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    dev = K.device()
    nets = {n: K.load_base_model(a.models, dev, f) for n, f in (("best", "sr_base.pth"), ("last", "sr_base_last.pth"))}
    rows = []

    def add(name, keep, out, hr, sites):
        e = out - hr
        low = blur(e, 8)
        for i, s in enumerate(sites):
            rows.append(dict(model=name, keep_colour=keep, site=s, psnr=psnr(out, hr)[i].item(),
                             mse_broad=(low[i] ** 2).mean().item(), mse_detail=((e - low)[i] ** 2).mean().item()))

    for b in make_loader(a.data, a.split, 16, num_workers=a.workers):
        lr, hr = b["lr_up"].to(dev), b["hr"].to(dev)
        add("bicubic", "-", lr, hr, b["site"])
        for n, net in nets.items():
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                c = net(lr) - lr
            for s in SIGMAS:
                add(n, str(s), lr + (c - blur(c, s) if s else c), hr, b["site"])
    df = pd.DataFrame(rows)
    g = df.groupby(["model", "keep_colour"], sort=False)
    t = df.pivot_table(index=["model", "keep_colour"], columns="site", values="psnr", sort=False)
    t.insert(0, "ALL", g.psnr.mean())
    t["rmse_broad"] = 1e4 * g.mse_broad.mean() ** 0.5
    t["rmse_detail"] = 1e4 * g.mse_detail.mean() ** 0.5
    print("PSNR in dB; RMSE x 10,000. keep_colour 0 = as trained\n")
    print(t.round(2).to_string())
    t.to_csv(Path(a.models) / "base_check.csv")
    print("\nsaved", Path(a.models) / "base_check.csv")


if __name__ == "__main__":
    main()
