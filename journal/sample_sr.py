"""Step 3: make the final images. final = frozen output + generated detail.

    python sample_sr.py --data /content/data --models MODELS_DIR --name base --split val --out OUTPUTS_DIR
    python sample_sr.py --data /content/data --models MODELS_DIR --name sr_white_s42 --split val --out OUTPUTS_DIR
    python sample_sr.py ... --average 8             # mean of 8 generated samples, saved in OUTPUTS_DIR/avg8

Writes <name>_<split>.npy: reflectance, (N,3,128,128), bands R,G,B, same order as <split>.csv. This is the
format evaluate_sr.py reads. float16 is used to save Drive space; its rounding error is far below the scores.

In Python, for inputs of another size such as 256 x 256 (sides must be multiples of 16):
    from sample_sr import Sharpener
    out = Sharpener(MODELS_DIR, "sr_white_s42")(lr_up, ids)      # lr_up: reflectance, already enlarged
"""
import argparse
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sr_common as K
from loader import make_loader
from sanc.diffusion import DiffusionSchedule
from train_sr import T, build_unet, predict_noise


def start_noise(patch_ids, shape, sample, seed, dev):
    """White noise fixed by patch and seed, so all noise types start from the same draw."""
    z = [torch.randn(shape, generator=torch.Generator().manual_seed(zlib.crc32(f"{p}|{seed}|{sample}".encode())))
         for p in patch_ids]
    return torch.stack(z).to(dev)


@torch.no_grad()
def generate_detail(unet, base, sched, kind, lr_up, base_out, z, steps=50, clip=10.0, amp=False):
    """Deterministic DDIM from pure coloured noise. Returns the detail in units of its std."""
    x = K.make_noise(kind, z, lr_up)
    ts = torch.linspace(T - 1, 0, steps).round().long().tolist()
    for i, t in enumerate(ts):
        ab = sched.ab[t]
        eps = predict_noise(unet, base, x, lr_up, base_out, torch.full((x.shape[0],), t, device=x.device), amp)
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-clip, clip)
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        abp = sched.ab[ts[i + 1]] if i + 1 < len(ts) else torch.ones_like(ab)
        x = abp.sqrt() * x0 + (1 - abp).sqrt() * eps
    return K.highpass(x)


class Sharpener:
    """The frozen model alone (name 'base') or with a trained diffusion model."""

    def __init__(self, models, name, steps=50, average=1):
        self.dev, self.steps, self.average = K.device(), steps, average
        self.amp = self.dev.type == "cuda"
        self.unet = None
        if name == "base":                        # needs neither sr_noise.py nor the detail std
            self.base = K.load_base_model(models, self.dev)
            return
        self.base, self.std = K.load_base(models, self.dev)
        ck = torch.load(Path(models) / f"{name}.pth", map_location=self.dev, weights_only=True)
        self.st = ck["settings"]
        if self.st["noise_source"] != K.NOISE_SOURCE or not np.allclose(self.st["detail_std"], self.std.flatten().tolist()):
            raise SystemExit("this model was trained with a different noise file or frozen model")
        self.unet = build_unet().to(self.dev)
        self.unet.load_state_dict(ck["model"])
        self.unet.eval()
        self.sched = DiffusionSchedule(T=T, device=self.dev)

    @torch.no_grad()
    def __call__(self, lr_up, ids):
        lr = lr_up.to(self.dev)
        with torch.autocast(self.dev.type, enabled=self.amp):
            y = self.base(lr)
        if self.unet is None:
            return y
        d = 0
        for s in range(self.average):
            z = start_noise(ids, lr.shape[1:], s, self.st["seed"], self.dev)
            d = d + generate_detail(self.unet, self.base, self.sched, self.st["noise"], lr, y, z, self.steps, amp=self.amp)
        return y + d / self.average * self.std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--name", required=True, help="base or sr_<noise>_s<seed>")
    ap.add_argument("--split", default="val", choices=("sample", "val", "test"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--average", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--final-test", action="store_true", help="needed for the test sites")
    args = ap.parse_args()
    if args.split == "test" and not args.final_test:
        raise SystemExit("The test sites are locked until the full runs. Use --split val.")
    model = Sharpener(args.models, args.name, args.steps, args.average)
    imgs, n, t0 = [], 0, time.time()
    for i, b in enumerate(make_loader(args.data, args.split, args.batch_size, num_workers=args.workers)):
        imgs.append(model(b["lr_up"], b["patch_id"]).cpu().numpy().astype(np.float16))
        n += len(b["site"])
        if i % 20 == 0:
            print(f"{n} images | {(time.time() - t0) / n:.2f} s/image", flush=True)
    folder = Path(args.out) / (f"avg{args.average}" if args.average > 1 else "")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{args.name}_{args.split}.npy"
    np.save(path, np.concatenate(imgs))
    print(f"saved {path} | {n} images")


if __name__ == "__main__":
    main()
