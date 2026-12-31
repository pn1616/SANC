"""Step 2: train the diffusion U-Net on the detail that the frozen model misses.

    detail = highpass(real 5 m - frozen output) / std          (std from train_base.py)
    x_t    = sqrt(ab_t) * detail + sqrt(1 - ab_t) * noise      (noise from sr_noise.make_noise)
    U-Net sees x_t, the enlarged 10 m image and the frozen output, and predicts the noise.

    python train_sr.py --data /content/data --models MODELS_DIR --noise white --seed 42

Saves sr_<noise>_s<seed>.pth (EMA weights). Every 2,000 steps it saves a restart file; running the same
command again after a disconnect continues from there and gives the same result as an unbroken run.
The network and settings are those of pipelines/12_reviews/train_arm_v2.py unless listed above.
"""
import argparse
import copy
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

import sr_common as K
from loader import make_loader
from sanc.diffusion import DiffusionSchedule
from sanc.models import DualBranchReverseUNet

T = 1000


def build_unet():
    return DualBranchReverseUNet(in_channels=9)        # x_t (3) + enlarged input (3) + frozen output (3)


def predict_noise(unet, base, x_t, lr_up, base_out, t, amp):
    """The noise has nothing below the cutoff, so the prediction is filtered the same way."""
    a, b = (lr_up - base.mean) / base.std, (base_out - base.mean) / base.std
    with torch.autocast(x_t.device.type, enabled=amp):
        e = unet(x_t, a, b, t)
    return K.highpass(e.float())


@torch.no_grad()
def ema_update(ema, model, decay):
    for e, p in zip(ema.state_dict().values(), model.state_dict().values()):
        if e.is_floating_point():
            e.lerp_(p, 1 - decay)
        else:
            e.copy_(p)


def one_loss(unet, base, std, sched, b, kind, gen, dev, amp):
    lr, hr = b["lr_up"].to(dev), b["hr"].to(dev)
    with torch.no_grad():
        with torch.autocast(dev.type, enabled=amp):
            y = base(lr)
        d = K.highpass(hr - y) / std
        eps = K.make_noise(kind, torch.randn(hr.shape, generator=gen, device=dev), lr)
        t = torch.randint(0, T, (hr.shape[0],), generator=gen, device=dev)
        x_t = sched.q_sample(d, t, eps)
    return F.mse_loss(predict_noise(unet, base, x_t, lr, y, t, amp), eps)


@torch.no_grad()
def validate(ema, base, std, sched, args, dev, amp):
    ema.eval()
    tot, n = 0.0, 0
    split = "sample" if args.split == "sample" else "val"
    for i, b in enumerate(make_loader(args.data, split, args.batch_size, num_workers=args.workers)):
        if i >= (2 if args.split == "sample" else 40):
            break
        tot, n = tot + one_loss(ema, base, std, sched, b, args.noise, K.step_generator(1234, i, dev), dev, amp).item(), n + 1
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--noise", required=True, choices=K.KINDS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--split", default="train", choices=("train", "sample"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    K.check_noise_source(args.split)
    dev, out = K.device(), Path(args.models)
    tag = f"sr_{args.noise}_s{args.seed}"
    final, last = out / f"{tag}.pth", out / f"{tag}_last.pth"
    if final.exists():
        print(final, "already exists, nothing to do")
        return

    base, std = K.load_base(out, dev)
    sched = DiffusionSchedule(T=T, device=dev)
    torch.manual_seed(args.seed)
    model = build_unet().to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    settings = {k: v for k, v in vars(args).items() if k not in ("data", "models", "workers", "save_every")}
    settings.update(noise_source=K.NOISE_SOURCE, T=T, detail_std=std.flatten().tolist())
    step, hist, spent = 0, [], 0.0
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=True)
        if ck["settings"] != settings:
            raise SystemExit(f"{last} was made with different settings:\n{ck['settings']}\nnow:\n{settings}")
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        step, hist, spent = ck["step"], ck["hist"], ck["seconds"]
        print("continuing from step", step)
    print(f"{tag} | {sum(p.numel() for p in model.parameters()):,} parameters | {args.steps} steps | {dev}", flush=True)

    model.train()
    t0, s0, run, k = time.time(), step, 0.0, 0
    if step < args.steps:
        for b in K.batches(args.data, args.split, args.batch_size, args.seed, step, args.workers):
            loss = one_loss(model, base, std, sched, b, args.noise, K.step_generator(args.seed, step, dev), dev, amp)
            if not torch.isfinite(loss):
                raise SystemExit(f"loss is {loss.item()} at step {step}: stop and report this run, do not delete it")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            step += 1
            ema_update(ema, model, min(args.ema, (1 + step) / (10 + step)))
            run, k = run + loss.item(), k + 1
            if step % 100 == 0:
                sp = (time.time() - t0) / (step - s0)
                print(f"step {step}/{args.steps} | loss {run / k:.4f} | {sp:.2f} s/step | about {sp * (args.steps - step) / 60:.0f} min left", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                v = validate(ema, base, std, sched, args, dev, amp)
                hist.append(dict(step=step, train_loss=run / k, val_loss=v))
                run, k = 0.0, 0
                print(f"  validation loss {v:.4f} | saved", flush=True)
                K.save_atomic(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                                   scaler=scaler.state_dict(), step=step, hist=hist, settings=settings,
                                   seconds=spent + time.time() - t0), last)
            if step >= args.steps:
                break
    pd.DataFrame(hist).to_csv(out / f"{tag}_history.csv", index=False)
    K.save_atomic(dict(model=ema.state_dict(), settings=settings, step=step), final)
    K.write_json(out / f"{tag}.json", dict(settings, train_hours=round((spent + time.time() - t0) / 3600, 3),
                                           gpu=torch.cuda.get_device_name() if amp else "cpu", torch=torch.__version__))
    last.unlink(missing_ok=True)                       # restart file no longer needed, saves Drive space
    print("saved", final)


if __name__ == "__main__":
    main()
