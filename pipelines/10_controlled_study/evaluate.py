"""E5 (Riduvarshini, Meghna) - score trained arms and classical baselines on the test split.

For every --model (a checkpoint written by train_arm.py; its noise type, seed
and T are read from the checkpoint) and every --eta:
    sample from pure coloured noise conditioned on I_low (n steps, generalised DDIM;
    eta=0 deterministic, eta=1 injects noise coloured like training every step)
and write one row per image with PSNR, SSIM, exposure-normalised PSNR/SSIM,
LPIPS (if installed), mean intensity and SegNL Dice / IoU / boundary F1.

--classical adds: low-light input, gain x1.8, fitted gain (train), CLAHE, and the
well-lit reference itself scored by SegNL (sanity row: SegNL must score high).

Usage:
    python pipelines/10_controlled_study/evaluate.py --metadata $U/unified_metadata.csv \
        --saliency-ckpt "$M/saliency_unified.pth" --segnl-ckpt "$M/segnl.pth" \
        --models "$M"/rev_white_T1000_s42.pth "$M"/rev_sanc_T1000_s42.pth \
        --eta 0 1 --classical --out "$SANC_ROOT/results/study/e5_seed42.csv"
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

import study as S
from sanc import config as C
from sanc.data import make_loader
from sanc.diffusion import DiffusionSchedule
from sanc.models import load_reverse_model, load_saliency_model
from sanc.utils import set_seed

LABEL = {"white": "White noise", "blue": "Blue noise", "sanc": "SANC", "sanc_norm": "SANC (pixel-normalised)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--saliency-ckpt", required=True)
    ap.add_argument("--segnl-ckpt", default=None)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--eta", type=float, nargs="+", default=[0.0])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--no-clip", action="store_true", help="do not clip x0 inside the sampler")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--classical", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    set_seed(args.sample_seed)
    dev = S.device()

    df = S.load_metadata(args.metadata)
    test = S.split(df, args.split)
    if args.limit:
        test = test.groupby("dataset").head(max(1, args.limit // 3)).reset_index(drop=True)
    print(f"{args.split}: {len(test)} images {test['dataset'].value_counts().to_dict()}")
    sal = load_saliency_model(args.saliency_ckpt, dev, return_probs=True)
    segnl = load_saliency_model(args.segnl_ckpt, dev, return_probs=True) if args.segnl_ckpt else None
    lp = S.Lpips(dev)
    loader = make_loader(test, args.batch_size)
    rows = []

    if args.classical:
        gains = S.fit_gains(S.split(df, "train"))
        print("fitted gains:", {k: round(v, 3) for k, v in gains.items()})
        for b in loader:
            low, ref, mask = b["low_light"].to(dev), b["original"].to(dev), b["mask"].to(dev)
            g = torch.tensor([gains[d] for d in b["dataset"]], device=dev).view(-1, 1, 1, 1)
            for name, o in {"Reference (well-lit)": ref, "Low-light input": low, "Brightness x1.8": S.gain(low, 1.8),
                            "Fitted gain (train)": S.gain(low, g), "CLAHE": S.clahe(low)}.items():
                rows += S.rows_from(S.image_metrics(o, ref, mask, segnl, lp), b, method=name, noise="-",
                                    train_seed=-1, eta=float("nan"), sample_seed=-1, ckpt="-")

    for path in args.models:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck.get("meta", {})
        noise, T, tseed = meta.get("noise"), meta.get("T", 1000), meta.get("seed", -1)
        if noise is None:
            raise SystemExit(f"{path}: no 'meta' block - was it written by train_arm.py?")
        if ck.get("epoch") != meta.get("epochs"):
            print(f"WARNING {path}: trained {ck.get('epoch')} of {meta.get('epochs')} epochs")
        rev = load_reverse_model(path, dev, verbose=False)
        sched = DiffusionSchedule(T=T, device=dev)
        nf = S.make_noise_fn(noise, meta.get("radius", "corner"))
        for eta in args.eta:
            t0 = time.time()
            for bi, b in enumerate(loader):
                low, ref, mask = b["low_light"].to(dev), b["original"].to(dev), b["mask"].to(dev)
                with torch.no_grad():
                    M = sal(low)
                gen = torch.Generator(device=dev).manual_seed(args.sample_seed * 1000 + bi)
                out = S.sample(rev, low, M, nf, sched, n_steps=args.steps, eta=eta, gen=gen,
                               clip_x0=not args.no_clip)
                rows += S.rows_from(S.image_metrics(out, ref, mask, segnl, lp), b,
                                    method=f"{LABEL[noise]} (eta={eta:g})", noise=noise, train_seed=tseed,
                                    eta=eta, sample_seed=args.sample_seed, ckpt=Path(path).name)
            print(f"{Path(path).name} eta={eta:g}: {time.time() - t0:.0f}s")

    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    S.write_json(Path(args.out).with_suffix(".json"), dict(vars(args), **S.env_info()))
    cols = [c for c in ["PSNR", "PSNR_expnorm", "SSIM", "SSIM_expnorm", "LPIPS", "mean_intensity",
                        "SegNL_Dice", "SegNL_BF1"] if c in res]
    print(res.groupby(["method", "train_seed"])[cols].mean().round(4).to_string())
    print("saved", args.out)


if __name__ == "__main__":
    main()
