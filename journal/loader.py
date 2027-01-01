"""SEN2VENuS loader for the SANC super-resolution paper (Sentinel-2 10 m -> 5 m, RGB).

    from loader import SRPairs, make_loader
    dl = make_loader("DATA_ROOT", "train", batch_size=8, seed=42)
    for b in dl:
        b["lr_up"]    # 10 m image enlarged to the 5 m grid by bicubic, (B,3,128,128)
        b["hr"]       # real 5 m image, same size
        b["site"], b["patch_id"]

Values are reflectance (stored integer / 10,000). Channels are R,G,B = B4,B3,B2.
Small negative values are set to 0 in both images before enlarging. Nothing else is clipped:
bright targets can exceed 1, and bicubic can still go slightly below 0 near sharp edges.

The two satellites are not perfectly lined up. The CSV files hold the measured shift of every pair
(fit_down, fit_right, in 5 m pixels, from align_pairs.py). With align=True (the default) the 5 m image is moved
by that fraction of a pixel onto the 10 m image, in training and in scoring, the same for every method.
The 10 m input is never changed. The 50-pair sample has no measured shifts and is not moved.

DATA_ROOT holds train.csv, val.csv, test.csv and arrays/<SITE>_lr.npy, <SITE>_hr.npy.
Split "sample" reads DATA_ROOT/sample/ (sample.csv, sample_lr.npy, sample_hr.npy) instead.
On Colab, copy DATA_ROOT from Drive to /content first: random reads from Drive are slow.
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCALE = 10000.0


def upsample(lr):
    """Bicubic x2, (3,h,w) -> (3,2h,2w). The one definition of 'enlarged' for the whole team."""
    return F.interpolate(lr[None], scale_factor=2, mode="bicubic", align_corners=False)[0]


def move(x, down, right, pad=16):
    """Moves (3,H,W) by a fraction of a pixel with the Fourier shift, which does not blur."""
    x = F.pad(x[None], (pad,) * 4, mode="reflect")
    fy = torch.fft.fftfreq(x.shape[-2])[:, None]
    fx = torch.fft.rfftfreq(x.shape[-1])[None]
    x = torch.fft.irfft2(torch.fft.rfft2(x) * torch.exp(-2j * np.pi * (fy * down + fx * right)), s=x.shape[-2:])
    return x[0, :, pad:-pad, pad:-pad]


class SRPairs(Dataset):
    """crop: 'random' (training), 'center' (repeatable scoring) or None (whole patch, 256 x 256 at 5 m).
    size is the crop side in 5 m pixels. Crops follow `seed`."""

    def __init__(self, root, split, crop="auto", size=128, augment=None, seed=42, align=True):
        self.root = root
        self.is_sample = split == "sample"
        csv = os.path.join(root, "sample", "sample.csv") if self.is_sample else os.path.join(root, f"{split}.csv")
        self.df = pd.read_csv(csv, dtype={"patch_id": str, "site": str})
        self.align = align and not self.is_sample
        if self.align and not {"fit_down", "fit_right"} <= set(self.df.columns):
            raise ValueError(f"{csv} has no fit_down and fit_right columns. Run align_pairs.py, or use the CSV files in sanc_journal/v2.")
        self.crop = ("random" if split == "train" else "center") if crop == "auto" else crop
        if self.crop not in ("random", "center", None):
            raise ValueError(f"unknown crop {crop!r}")
        if size % 2:
            raise ValueError("size must be even")
        self.size = size
        self.augment = (split == "train") if augment is None else augment
        self._arr = {}
        self.seed = seed
        self._gen = None

    def _rand(self, n):
        if self._gen is None:  # each worker gets its own stream, renewed every epoch
            w = torch.utils.data.get_worker_info()
            self._gen = torch.Generator().manual_seed(w.seed if w else self.seed)
        return int(torch.randint(n, (), generator=self._gen))

    def __len__(self):
        return len(self.df)

    def _open(self, site, kind):
        key = (site, kind)
        if key not in self._arr:  # opened lazily, so each worker has its own handle
            path = (os.path.join(self.root, "sample", f"sample_{kind}.npy") if self.is_sample
                    else os.path.join(self.root, "arrays", f"{site}_{kind}.npy"))
            self._arr[key] = np.load(path, mmap_mode="r")
        return self._arr[key]

    def __getitem__(self, i):
        r = self.df.iloc[i]
        lr = torch.from_numpy(np.array(self._open(r.site, "lr")[r.row], dtype=np.float32)).clamp(min=0) / SCALE
        hr = torch.from_numpy(np.array(self._open(r.site, "hr")[r.row], dtype=np.float32)).clamp(min=0) / SCALE
        if self.align:
            hr = move(hr, -float(r.fit_down), -float(r.fit_right)).clamp(min=0)
        if self.crop:
            s = self.size // 2
            my, mx = lr.shape[1] - s, lr.shape[2] - s
            if self.crop == "random":
                y, x = self._rand(my + 1), self._rand(mx + 1)
            else:
                y, x = my // 2, mx // 2
            lr = lr[:, y:y + s, x:x + s]
            hr = hr[:, 2 * y:2 * (y + s), 2 * x:2 * (x + s)]
        if self.augment:  # flips and 90-degree turns, the same for both images
            k, f = self._rand(4), self._rand(2)
            lr, hr = torch.rot90(lr, k, (1, 2)), torch.rot90(hr, k, (1, 2))
            if f:
                lr, hr = lr.flip(2), hr.flip(2)
        return {"lr_up": upsample(lr.contiguous()), "hr": hr.contiguous(), "site": r.site, "patch_id": r.patch_id}

    def __getstate__(self):  # do not send open files to workers
        d = dict(self.__dict__)
        d["_arr"] = {}
        d["_gen"] = None
        return d


def make_loader(root, split, batch_size=8, seed=42, num_workers=2, **kw):
    ds = SRPairs(root, split, seed=seed, **kw)
    train = split == "train"
    g = torch.Generator().manual_seed(seed)  # same seed -> same order and crops
    return DataLoader(ds, batch_size=batch_size, shuffle=train, drop_last=train, generator=g,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())


if __name__ == "__main__":
    import sys
    root, split = sys.argv[1], sys.argv[2]
    b = next(iter(make_loader(root, split, num_workers=0)))
    for k in ("lr_up", "hr"):
        print(k, tuple(b[k].shape), f"min {b[k].min():.4f} mean {b[k].mean():.4f} max {b[k].max():.4f}")
    print(b["site"], b["patch_id"])
