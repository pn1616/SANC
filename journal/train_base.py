"""Step 1: train the small SwinIR-type sharpening model once, then freeze it.

Input: the 10 m image already enlarged to 128 x 128. Output: a 5 m image of the same size.
The enlarged image is folded to 64 x 64 (pixel-unshuffle), so attention runs at the 10 m grid, and the
network predicts a correction to the enlarged image. An untrained model therefore equals bicubic.

    python train_base.py --data /content/data --out MODELS_DIR
    python train_base.py --data /content/data --out MODELS_DIR --stats-only    # after sr_noise.py changes

Writes sr_base.pth (best on validation), sr_base_detail_std.json, sr_base_history.csv.
Running the same command again after a disconnect continues from the last checkpoint.
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- model
def windows(x, w):                                   # (B,H,W,C) -> (B*n, w*w, C)
    B, H, W, C = x.shape
    return x.view(B, H // w, w, W // w, w, C).transpose(2, 3).reshape(-1, w * w, C)


def unwindows(x, w, H, W):
    C = x.shape[-1]
    return x.view(-1, H // w, W // w, w, w, C).transpose(2, 3).reshape(-1, H, W, C)


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, w, shift, mlp=2):
        super().__init__()
        self.heads, self.w, self.shift = heads, w, shift
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp * dim), nn.GELU(), nn.Linear(mlp * dim, dim))
        self.rel = nn.Parameter(torch.zeros((2 * w - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rel, std=0.02)
        c = torch.stack(torch.meshgrid(torch.arange(w), torch.arange(w), indexing="ij")).flatten(1)
        d = c[:, :, None] - c[:, None] + w - 1
        self.register_buffer("idx", d[0] * (2 * w - 1) + d[1], persistent=False)
        self._mask = {}

    def mask(self, H, W, dev):
        """Pixels that meet only because of the cyclic shift must not attend to each other."""
        if (H, W, dev) not in self._mask:
            m = torch.zeros(1, H, W, 1, device=dev)
            cuts = (slice(0, -self.w), slice(-self.w, -self.shift), slice(-self.shift, None))
            for i, a in enumerate(cuts):
                for j, b in enumerate(cuts):
                    m[:, a, b] = 3 * i + j
            m = windows(m, self.w).squeeze(-1)
            self._mask[(H, W, dev)] = (m[:, None] == m[:, :, None])
        return self._mask[(H, W, dev)]

    def forward(self, x):
        B, H, W, C = x.shape
        h = self.n1(x)
        if self.shift:
            h = h.roll((-self.shift, -self.shift), (1, 2))
        h = windows(h, self.w)
        n = h.shape[1]
        q, k, v = self.qkv(h).view(-1, n, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        bias = self.rel[self.idx].permute(2, 0, 1)[None]
        if self.shift:
            m = self.mask(H, W, x.device).repeat(B, 1, 1)[:, None]
            bias = bias.masked_fill(~m, -1e4)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        h = unwindows(self.proj(h.transpose(1, 2).reshape(-1, n, C)), self.w, H, W)
        if self.shift:
            h = h.roll((self.shift, self.shift), (1, 2))
        x = x + h
        return x + self.mlp(self.n2(x))


class Group(nn.Module):
    def __init__(self, dim, depth, heads, w):
        super().__init__()
        self.blocks = nn.Sequential(*[SwinBlock(dim, heads, w, 0 if i % 2 == 0 else w // 2) for i in range(depth)])
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):                            # (B,C,H,W)
        return x + self.conv(self.blocks(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))


def blur(x, sigma):
    """Gaussian blur; sigma in 5 m pixels. sigma = inf gives the mean of each band."""
    if sigma == float("inf"):
        return x.mean((-2, -1), keepdim=True).expand_as(x)
    r = min(int(3 * sigma + 0.5), min(x.shape[-2:]) - 1)
    a = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    g = torch.exp(-a ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).repeat(x.shape[1], 1, 1)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), g[:, :, None, :], groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), g[:, :, :, None], groups=c)


class SwinSR(nn.Module):
    """keep_colour = 0: the correction is free. keep_colour = s: the blurred part of the correction (Gaussian,
    sigma s pixels) is removed, so the model can sharpen but cannot change the colour of an area."""

    def __init__(self, dim=60, groups=4, depth=6, heads=6, window=8, mean=(0., 0., 0.), std=(1., 1., 1.),
                 keep_colour=0.):
        super().__init__()
        self.window, self.keep_colour = window, keep_colour
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.head = nn.Conv2d(12, dim, 3, padding=1)
        self.body = nn.Sequential(*[Group(dim, depth, heads, window) for _ in range(groups)],
                                  nn.Conv2d(dim, dim, 3, padding=1))
        self.tail = nn.Sequential(nn.Conv2d(dim, 4 * dim, 3, padding=1), nn.PixelShuffle(2), nn.GELU(),
                                  nn.Conv2d(dim, 3, 3, padding=1))
        nn.init.zeros_(self.tail[-1].weight)
        nn.init.zeros_(self.tail[-1].bias)

    def forward(self, lr_up):
        assert lr_up.shape[-1] % (2 * self.window) == 0 and lr_up.shape[-2] % (2 * self.window) == 0
        f = self.head(F.pixel_unshuffle((lr_up - self.mean) / self.std, 2))
        c = self.tail(f + self.body(f)).float() * self.std
        return lr_up + (c - blur(c, self.keep_colour) if self.keep_colour else c)


# ---------------------------------------------------------------- training
def psnr(a, b):
    return -10 * torch.log10(((a - b) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-12))


@torch.no_grad()
def validate(net, args, dev, amp):
    from loader import make_loader
    net.eval()
    m, c = [], []
    for i, b in enumerate(make_loader(args.data, args.val_split, args.batch_size, num_workers=args.workers)):
        if args.val_batches and i >= args.val_batches:
            break
        lr, hr = b["lr_up"].to(dev), b["hr"].to(dev)
        with torch.autocast(dev.type, enabled=amp):
            out = net(lr)
        m.append(psnr(out, hr))
        c.append(psnr(lr, hr))
    net.train()
    return torch.cat(m).mean().item(), torch.cat(c).mean().item()


@torch.no_grad()
def image_stats(args, n=100):
    from sr_common import batches
    s, s2, k = 0, 0, 0
    for i, b in enumerate(batches(args.data, args.split, args.batch_size, 0, num_workers=args.workers)):
        if i >= n:
            break
        x = b["lr_up"].double()
        s, s2, k = s + x.mean((0, 2, 3)), s2 + (x ** 2).mean((0, 2, 3)), k + 1
    m = s / k
    return m.tolist(), (s2 / k - m ** 2).sqrt().tolist()


@torch.no_grad()
def detail_std(args, dev, n):
    """Per-band standard deviation of highpass(real - frozen output) on training crops."""
    import sr_common as K
    ck = torch.load(Path(args.out) / "sr_base.pth", map_location=dev, weights_only=True)
    net = SwinSR(**ck["config"]).to(dev).eval()
    net.load_state_dict(ck["model"])
    s2, k = 0, 0
    for i, b in enumerate(K.batches(args.data, args.split, args.batch_size, 1, num_workers=args.workers)):
        if i >= n:
            break
        d = K.highpass(b["hr"].to(dev) - net(b["lr_up"].to(dev)))
        s2, k = s2 + (d.double() ** 2).mean((0, 2, 3)), k + 1
    std = (s2 / k).sqrt().tolist()
    K.write_json(Path(args.out) / "sr_base_detail_std.json",
                 dict(std=std, filter=K.NOISE_SOURCE, batches=k, split=args.split))
    print("detail std (R,G,B):", [round(v, 5) for v in std], "| filter:", K.NOISE_SOURCE)


def main():
    import sr_common as K
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="models folder")
    ap.add_argument("--split", default="train", choices=("train", "sample"))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stats-batches", type=int, default=300)
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()
    args.val_split = "sample" if args.split == "sample" else "val"
    args.val_batches = 2 if args.split == "sample" else None
    dev, out = K.device(), Path(args.out)
    # The model itself does not need sr_noise.py; only the detail std at the end does.
    if args.stats_only:
        K.check_noise_source(args.split)
        return detail_std(args, dev, args.stats_batches)

    last, best = out / "sr_base_last.pth", out / "sr_base.pth"
    ck = torch.load(last, map_location=dev, weights_only=True) if last.exists() else None
    if ck:
        cfg = ck["config"]
        if ck["split"] != args.split or ck["steps"] != args.steps:
            raise SystemExit(f"{last} belongs to a different run (split {ck['split']}, {ck['steps']} steps). Use another --out folder.")
    else:
        mean, std = image_stats(args)
        cfg = dict(mean=mean, std=std, keep_colour=float("inf"))   # may sharpen, may not change the average colour
    torch.manual_seed(args.seed)
    net = SwinSR(**cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-6)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    step, top, hist = 0, -1e9, []
    if ck:
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        step, top, hist = ck["step"], ck["top"], ck["hist"]
        print("continuing from step", step)
    print(f"base model | {sum(p.numel() for p in net.parameters()):,} parameters | {args.steps} steps | {dev}", flush=True)

    net.train()
    w = net.std
    t0, s0, run, k = time.time(), step, 0.0, 0
    if step < args.steps:
        for b in K.batches(args.data, args.split, args.batch_size, args.seed, step, args.workers):
            lr, hr = b["lr_up"].to(dev), b["hr"].to(dev)
            with torch.autocast(dev.type, enabled=amp):
                pred = net(lr)
            loss = ((pred.float() - hr) / w).abs().mean()          # L1, each band on a similar scale
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            step, run, k = step + 1, run + loss.item(), k + 1
            if step % 100 == 0:
                sp = (time.time() - t0) / (step - s0)
                print(f"step {step}/{args.steps} | L1 {run / k:.4f} | {sp:.2f} s/step | about {sp * (args.steps - step) / 60:.0f} min left", flush=True)
                run, k = 0.0, 0
            if step % args.save_every == 0 or step == args.steps:
                p, bic = validate(net, args, dev, amp)
                hist.append(dict(step=step, val_psnr=p, bicubic_psnr=bic))
                print(f"  validation PSNR {p:.2f} dB | bicubic {bic:.2f} dB", flush=True)
                if p > top:
                    top = p
                    K.save_atomic(dict(config=cfg, model=net.state_dict(), step=step, val_psnr=p, split=args.split), best)
                K.save_atomic(dict(config=cfg, model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                                   scaler=scaler.state_dict(), step=step, steps=args.steps, top=top, hist=hist,
                                   split=args.split), last)
                pd.DataFrame(hist).to_csv(out / "sr_base_history.csv", index=False)
            if step >= args.steps:
                break
    print(f"best validation PSNR {top:.2f} dB, saved in {best}")
    if K.NOISE_SOURCE == "standin" and args.split != "sample":
        print("Model finished. When sr_noise.py is in this folder, run the same command with --stats-only.")
    else:
        detail_std(args, dev, args.stats_batches)


if __name__ == "__main__":
    main()
