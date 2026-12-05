"""E4 (Meghna, Pavithra) - matched diffusion training, one noise arm and one seed per call.

Every arm uses the SAME network (DualBranchReverseUNet, inputs [x_t, I_low, M]),
the same saliency checkpoint, data, schedule, optimiser and epochs. Only the
noise differs:  white | blue | sanc | sanc_norm   (audit F2, M1)

Default schedule: T = 1000 linear (beta 1e-4 -> 0.02), alpha_bar_T ~ 4e-5, so
the last training state is essentially pure noise and sampling can start from
noise conditioned on I_low (audit F1).

Colab disconnects: the checkpoint is rewritten after every epoch with the
optimiser state; rerunning the same command resumes.

Usage:
    python pipelines/10_controlled_study/train_arm.py --metadata $U/unified_metadata.csv \
        --saliency-ckpt "$SANC_ROOT/models/study/saliency_unified.pth" \
        --noise sanc --seed 42 --out-dir "$SANC_ROOT/models/study"
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

import study as S
from sanc import config as C
from sanc.data import make_loader
from sanc.diffusion import DiffusionSchedule
from sanc.models import DualBranchReverseUNet, load_saliency_model
from sanc.utils import count_parameters, set_seed


@torch.no_grad()
def val_mse(model, sal, noise_fn, sched, loader, dev, seed, max_batches=10):
    """Noise-prediction MSE on validation images at fixed timesteps (same draws every epoch)."""
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    tot, n = 0.0, 0
    for bi, b in enumerate(loader):
        if bi >= max_batches:
            break
        low, x0 = b["low_light"].to(dev), b["original"].to(dev)
        M = sal(low)
        eps = noise_fn(torch.randn(x0.shape, generator=g, device=dev), M)
        t = torch.randint(0, sched.T, (x0.shape[0],), generator=g, device=dev)
        pred = model(sched.q_sample(x0, t, eps), low, M, t)
        tot, n = tot + F.mse_loss(pred, eps).item(), n + 1
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--saliency-ckpt", required=True)
    ap.add_argument("--noise", choices=S.NOISE_KINDS, required=True)
    ap.add_argument("--radius", choices=["corner", "nyquist"], default="corner")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=C.REVERSE_LR)
    ap.add_argument("--wd", type=float, default=C.REVERSE_WEIGHT_DECAY)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default=None, help="checkpoint name (default: rev_<noise>_T<T>_s<seed>)")
    ap.add_argument("--max-batches", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = S.device()
    tag = args.tag or f"rev_{args.noise}{'' if args.radius == 'corner' else '_nyq'}_T{args.T}_s{args.seed}"
    ckpt = Path(args.out_dir) / f"{tag}.pth"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    df = S.load_metadata(args.metadata)
    tr, va = S.split(df, "train"), S.split(df, "val")
    loader = make_loader(tr, args.batch_size, shuffle=True)
    vloader = make_loader(va, args.batch_size)
    sal = load_saliency_model(args.saliency_ckpt, dev, return_probs=True)
    sal.eval()
    noise_fn = S.make_noise_fn(args.noise, args.radius)
    sched = DiffusionSchedule(T=args.T, device=dev)
    model = DualBranchReverseUNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    print(f"{tag} | params {count_parameters(model):,} | train {len(tr)} val {len(va)} | "
          f"alpha_bar_T {sched.alpha_bars[-1].item():.2e} | device {dev}")

    start, hist = 1, []
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        start, hist = ck["epoch"] + 1, ck.get("history", [])
        torch.set_rng_state(ck["cpu_rng"])
        print(f"resuming from epoch {ck['epoch']}")

    for ep in range(start, args.epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for bi, b in enumerate(loader):
            if args.max_batches and bi >= args.max_batches:
                break
            low, x0 = b["low_light"].to(dev), b["original"].to(dev)
            with torch.no_grad():
                M = sal(low)
                eps = noise_fn(torch.randn_like(x0), M)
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
                    "meta": dict(noise=args.noise, radius=args.radius, seed=args.seed, T=args.T,
                                 epochs=args.epochs, saliency_ckpt=args.saliency_ckpt, metadata=args.metadata)},
                   ckpt)
        print(f"epoch {ep:02d}/{args.epochs} | train {run / max(n, 1):.5f} | val MSE {v:.5f} | {time.time() - t0:.0f}s")

    pd.DataFrame(hist).to_csv(ckpt.with_suffix(".history.csv"), index=False)
    S.write_json(ckpt.with_suffix(".json"), dict(vars(args), tag=tag, **S.env_info()))
    print("saved", ckpt)


if __name__ == "__main__":
    main()
