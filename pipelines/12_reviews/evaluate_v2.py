"""Score diffusion arms and classical baselines with the extended metrics (runner, Meghna).

Same sampler and settings as pipeline 10's evaluate.py (generalised DDIM from
pure coloured noise, 50 steps, eta 0 / 1, x0 clipping, sample seed 0 with
generator seed sample_seed*1000 + batch index) so pipeline-10 checkpoints give
the same images; only the metric set is larger (metrics_v2.score) and A-SANC
checkpoints are supported.  One row per image, schema I2:
    method, noise, train_seed, eta, sample_seed, ckpt, size, dataset, filename, <metrics>

--classical adds: well-lit reference (SegNL sanity row), low-light input,
gain x1.8, fitted gain (train split), CLAHE, MSRCR.
--save-dir writes every output as PNG (<save-dir>/<method>/<dataset>/<stem>.png)
for qualitative figures.

Usage:
    python pipelines/12_reviews/evaluate_v2.py --metadata $U --saliency-ckpt $M/saliency_unified.pth \
        --segnl-ckpt $M/segnl.pth --models $M/rev_white_T1000_s42.pth $MR/rev_asanc_128_T1000_s42.pth \
        --eta 1 --size 128 --classical --out $RR/v2_seed42.csv
"""
import os
import sys

if "--size" in sys.argv:
    os.environ["SANC_IMAGE_SIZE"] = sys.argv[sys.argv.index("--size") + 1]

import argparse  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import adaptive_noise as A  # noqa: E402
import metrics_v2 as MV  # noqa: E402
import study as S  # noqa: E402
from baselines.msrcr import msrcr  # noqa: E402
from sanc import config as C  # noqa: E402
from sanc.data import make_loader  # noqa: E402
from sanc.diffusion import DiffusionSchedule  # noqa: E402
from sanc.models import load_reverse_model, load_saliency_model  # noqa: E402
from sanc.utils import set_seed  # noqa: E402


def rows_from(metrics, batch, **fields):
    n = len(batch["filename"])
    return [dict(fields, dataset=batch["dataset"][k], filename=batch["filename"][k],
                 **{name: float(v[k]) for name, v in metrics.items()}) for k in range(n)]


def save_batch(out, batch, root, method):
    if root is None:
        return
    safe = re.sub(r"[^A-Za-z0-9_.=()-]+", "_", method)
    for k in range(out.shape[0]):
        p = Path(root) / safe / batch["dataset"][k] / (Path(str(batch["filename"][k])).stem + ".png")
        p.parent.mkdir(parents=True, exist_ok=True)
        arr = (out[k].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        Image.fromarray(arr).save(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--saliency-ckpt", required=True)
    ap.add_argument("--segnl-ckpt", default=None)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--eta", type=float, nargs="+", default=[1.0])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--classical", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only")
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert C.IMAGE_SIZE == args.size
    set_seed(args.sample_seed)
    dev = S.device()

    df = S.load_metadata(args.metadata)
    test = S.split(df, args.split)
    if args.limit:
        test = test.groupby("dataset").head(max(1, args.limit // 3)).reset_index(drop=True)
    print(f"{args.split}: {len(test)} images {test['dataset'].value_counts().to_dict()} | size {args.size}")
    sal = load_saliency_model(args.saliency_ckpt, dev, return_probs=True)
    segnl = load_saliency_model(args.segnl_ckpt, dev, return_probs=True) if args.segnl_ckpt else None
    lp = S.Lpips(dev)
    loader = make_loader(test, args.batch_size)
    rows = []
    base = dict(sample_seed=-1, ckpt="-", size=args.size)

    if args.classical:
        gains = S.fit_gains(S.split(df, "train"))
        print("fitted gains:", {k: round(v, 3) for k, v in gains.items()})
        for b in loader:
            low, ref, mask = b["low_light"].to(dev), b["original"].to(dev), b["mask"].to(dev)
            g = torch.tensor([gains[d] for d in b["dataset"]], device=dev).view(-1, 1, 1, 1)
            outs = {"Reference (well-lit)": ref, "Low-light input": low, "Brightness x1.8": S.gain(low, 1.8),
                    "Fitted gain (train)": S.gain(low, g), "CLAHE": S.clahe(low), "MSRCR": msrcr(low)}
            for name, o in outs.items():
                rows += rows_from(MV.score(o, ref, mask, segnl, lp), b, method=name, noise="-",
                                  train_seed=-1, eta=float("nan"), **base)
                save_batch(o, b, args.save_dir, name)

    for path in args.models:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck.get("meta", {})
        noise, T, tseed = meta.get("noise"), meta.get("T", 1000), meta.get("seed", -1)
        msize = meta.get("size", 128)
        if noise is None:
            raise SystemExit(f"{path}: no 'meta' block - was it written by train_arm(_v2).py?")
        if msize != args.size:
            raise SystemExit(f"{path} was trained at {msize}, evaluation size is {args.size}")
        if ck.get("epoch") != meta.get("epochs"):
            print(f"WARNING {path}: trained {ck.get('epoch')} of {meta.get('epochs')} epochs")
        rev = load_reverse_model(path, dev, verbose=False)
        sched = DiffusionSchedule(T=T, device=dev)
        nf = A.get_noise_fn(noise, meta.get("radius", "corner"))
        for eta in args.eta:
            t0 = time.time()
            method = f"{A.method_label(meta)} (eta={eta:g})"
            for bi, b in enumerate(loader):
                low, ref, mask = b["low_light"].to(dev), b["original"].to(dev), b["mask"].to(dev)
                with torch.no_grad():
                    M = sal(low)
                gen = torch.Generator(device=dev).manual_seed(args.sample_seed * 1000 + bi)
                out = S.sample(rev, low, M, lambda z, MM, _low=low: nf(z, MM, _low), sched, n_steps=args.steps,
                               eta=eta, gen=gen, clip_x0=True)
                rows += rows_from(MV.score(out, ref, mask, segnl, lp), b, method=method, noise=noise,
                                  train_seed=tseed, eta=eta, sample_seed=args.sample_seed, ckpt=Path(path).name,
                                  size=args.size)
                save_batch(out, b, args.save_dir, f"{method}_s{tseed}")
            print(f"{Path(path).name} eta={eta:g}: {time.time() - t0:.0f}s", flush=True)
        # write after every model so a disconnect loses at most one model
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)

    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    S.write_json(Path(args.out).with_suffix(".json"), dict(vars(args), **S.env_info()))
    cols = [c for c in ["PSNR", "SSIM", "MS_SSIM", "LPIPS", "GMSD", "EPI", "SegNL_Dice", "SegNL_BIoU",
                        "SegNL_HD95"] if c in res]
    print(res.groupby(["method", "train_seed"])[cols].mean().round(4).to_string())
    print("saved", args.out)


if __name__ == "__main__":
    main()
