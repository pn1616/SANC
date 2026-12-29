"""Matched diffusion training, v2 (runner owned by Meghna; used by everyone).

Identical to pipeline 10's train_arm.py (same DualBranchReverseUNet, saliency
checkpoint, data, T = 1000 linear schedule, AdamW 1e-4 / wd 1e-4, batch 8,
30 epochs, per-epoch checkpoint with resume) except:
  * noise kinds include the A-SANC variants (adaptive_noise.py), which also
    receive the low-light image;
  * ``--size`` sets the image size (128 or 256) before anything is imported;
    the metadata must point to low-light images degraded at that size
    (degrade_all.py --size), which is checked on the first image.

Usage:
    python pipelines/12_reviews/train_arm_v2.py --metadata $U --saliency-ckpt $M/saliency_unified.pth \
        --noise asanc --seed 42 --size 128 --out-dir "$SANC_ROOT/models/revision/128"
"""
import os
import sys

if "--size" in sys.argv:                       # must happen before sanc.config is imported
    os.environ["SANC_IMAGE_SIZE"] = sys.argv[sys.argv.index("--size") + 1]

import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

import adaptive_noise as A  # noqa: E402
import study as S  # noqa: E402  (pipeline 10, put on sys.path by adaptive_noise)
from sanc import config as C  # noqa: E402
from sanc.data import make_loader  # noqa: E402
from sanc.diffusion import DiffusionSchedule  # noqa: E402
from sanc.models import DualBranchReverseUNet, load_saliency_model  # noqa: E402
from sanc.utils import count_parameters, set_seed  # noqa: E402


def check_size(df, size):
    w, h = Image.open(df["low_light"].iloc[0]).size
    if (w, h) != (size, size):
        raise SystemExit(f"low-light images are {w}x{h} but --size {size}: degrade at this size first "
                         f"(degrade_all.py --size {size}); upsampled inputs would change the protocol")


@torch.no_grad()
def val_mse(model, sal, noise_fn, sched, loader, dev, seed, max_batches=10):
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    tot, n = 0.0, 0
    for bi, b in enumerate(loader):
        if bi >= max_batches:
            break
        low, x0 = b["low_light"].to(dev), b["original"].to(dev)
        M = sal(low)
        eps = noise_fn(torch.randn(x0.shape, generator=g, device=dev), M, low)
        t = torch.randint(0, sched.T, (x0.shape[0],), generator=g, device=dev)
        pred = model(sched.q_sample(x0, t, eps), low, M, t)
        tot, n = tot + F.mse_loss(pred, eps).item(), n + 1
    model.train()
    return tot / max(n, 1)


def exposure_augment(x0, gen, gain=(0.3, 1.0), gamma=(1.0, 2.0), noise_std=C.LOW_LIGHT_NOISE_STD):
    """Same degradation model as degrade_all.py, but gain and gamma are drawn per image instead of fixed
    at 0.40 / 1.5. (1.0, 1.0) leaves the image unchanged, so the model also sees well-exposed inputs."""
    u = torch.rand(2, x0.shape[0], 1, 1, 1, generator=gen, device=x0.device)
    g = gain[0] + (gain[1] - gain[0]) * u[0]
    y = gamma[0] + (gamma[1] - gamma[0]) * u[1]
    n = noise_std * torch.randn(x0.shape, generator=gen, device=x0.device)
    return (((g * x0).clamp(0, 1) ** y + n).clamp(0, 1) * 255).round() / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exposure-aug", action="store_true",
                    help="draw gain in [0.3, 1] and gamma in [1, 2] per training image instead of 0.40 / 1.5")
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--saliency-ckpt", required=True)
    ap.add_argument("--noise", choices=A.ALL_KINDS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=C.REVERSE_LR)
    ap.add_argument("--wd", type=float, default=C.REVERSE_WEIGHT_DECAY)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max-batches", type=int, default=None, help="smoke tests only")
    ap.add_argument("--skip-size-check", action="store_true", help="smoke tests only")
    args = ap.parse_args()
    assert C.IMAGE_SIZE == args.size, (C.IMAGE_SIZE, args.size)

    set_seed(args.seed)
    dev = S.device()
    tag = args.tag or f"rev_{args.noise}_{args.size}_T{args.T}_s{args.seed}" + ("_xaug" if args.exposure_aug else "")
    ckpt = Path(args.out_dir) / f"{tag}.pth"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    df = S.load_metadata(args.metadata)
    if not args.skip_size_check:
        check_size(df, args.size)
    tr, va = S.split(df, "train"), S.split(df, "val")
    loader = make_loader(tr, args.batch_size, shuffle=True)
    vloader = make_loader(va, args.batch_size)
    sal = load_saliency_model(args.saliency_ckpt, dev, return_probs=True)
    sal.eval()
    noise_fn = A.get_noise_fn(args.noise)
    sched = DiffusionSchedule(T=args.T, device=dev)
    model = DualBranchReverseUNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    print(f"{tag} | params {count_parameters(model):,} | train {len(tr)} val {len(va)} | size {args.size} | "
          f"alpha_bar_T {sched.alpha_bars[-1].item():.2e} | device {dev}")

    start, hist = 1, []
    if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=False)["epoch"] >= args.epochs:
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        start, hist = ck["epoch"] + 1, ck.get("history", [])
        torch.set_rng_state(ck["cpu_rng"].cpu())
        print(f"resuming from epoch {ck['epoch']}")

    for ep in range(start, args.epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        agen = torch.Generator(device=dev).manual_seed(args.seed * 1000 + ep)   # augmentation draws only
        for bi, b in enumerate(loader):
            if args.max_batches and bi >= args.max_batches:
                break
            low, x0 = b["low_light"].to(dev), b["original"].to(dev)
            with torch.no_grad():
                if args.exposure_aug:
                    low = exposure_augment(x0, agen)
                M = sal(low)
                eps = noise_fn(torch.randn_like(x0), M, low)
            t = torch.randint(0, sched.T, (x0.shape[0],), device=dev)
            loss = F.mse_loss(model(sched.q_sample(x0, t, eps), low, M, t), eps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run, n = run + loss.item(), n + 1
        v = val_mse(model, sal, noise_fn, sched, vloader, dev, seed=1234,
                    max_batches=2 if args.max_batches else 10)
        hist.append(dict(epoch=ep, train_loss=run / max(n, 1), val_mse=v, seconds=time.time() - t0))
        torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(),
                    "history": hist, "cpu_rng": torch.get_rng_state(),
                    "meta": dict(noise=args.noise, radius="corner", seed=args.seed, T=args.T, size=args.size,
                                 epochs=args.epochs, exposure_aug=args.exposure_aug, saliency_ckpt=args.saliency_ckpt, metadata=args.metadata)},
                   ckpt)
        print(f"epoch {ep:02d}/{args.epochs} | train {run / max(n, 1):.5f} | val MSE {v:.5f} | {time.time() - t0:.0f}s",
              flush=True)

    pd.DataFrame(hist).to_csv(ckpt.with_suffix(".history.csv"), index=False)
    S.write_json(ckpt.with_suffix(".json"), dict(vars(args), tag=tag, **S.env_info()))
    print("saved", ckpt)


if __name__ == "__main__":
    main()
