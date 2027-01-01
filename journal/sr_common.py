"""Shared pieces for train_base.py, train_sr.py and sample_sr.py (Riduvarshini).

Noise and the high-pass filter come from Madhav's sr_noise.py:
    make_noise(kind, z, lr_up)   kind: white | asanc | shuffled | global | reversed
    highpass(x)                  removes everything below the cutoff, (B,C,H,W) -> same shape
Until that file exists, a stand-in (white noise only) lets the scripts be tested on the sample.
Real runs refuse to use the stand-in.
"""
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # repository root, for the `sanc` package
from loader import make_loader                # noqa: E402

KINDS = ("white", "asanc", "shuffled", "global", "reversed")
CUTOFF = 0.25                                 # in units of the diagonal corner frequency, must equal CUTOFF in sr_noise.py


def _standin_highpass(x):
    H, W = x.shape[-2:]
    fy, fx = torch.fft.fftfreq(H, device=x.device), torch.fft.fftfreq(W, device=x.device)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    keep = (r / r.max() >= CUTOFF).float()
    return torch.fft.ifft2(torch.fft.fft2(x.float()) * keep).real


def _standin_noise(kind, z, lr_up):
    if kind != "white":
        raise SystemExit(f"noise '{kind}' needs Madhav's sr_noise.py in the journal folder")
    e = _standin_highpass(z)
    return e / e.std(dim=(-2, -1), keepdim=True)


if (HERE / "sr_noise.py").exists():
    from sr_noise import CUTOFF, highpass, make_noise  # noqa: E402
    NOISE_SOURCE = f"sr_noise, cutoff {CUTOFF}, aligned pairs"   # stored with every model, so older ones are refused
else:
    highpass, make_noise, NOISE_SOURCE = _standin_highpass, _standin_noise, "standin"


def check_noise_source(split):
    if NOISE_SOURCE == "standin":
        if split != "sample":
            raise SystemExit("sr_noise.py is missing. Only the 'sample' split can run without it.")
        print("NOTE: sr_noise.py not found, using the stand-in filter. Fine for a test, not for results.")


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batches(root, split, batch_size, seed, start_step=0, num_workers=2):
    """Endless random crops. Epoch k always has the same order and crops for a given seed, so a
    restarted run continues with exactly the batches it would have seen without the interruption."""
    def epoch_loader(k):
        return make_loader(root, split, batch_size=batch_size, seed=seed * 1000 + k,
                           num_workers=num_workers, crop="random", augment=True)
    n = len(epoch_loader(0))
    epoch, skip = divmod(start_step, n)
    while True:
        for i, b in enumerate(epoch_loader(epoch)):
            if i >= skip:
                yield b
        epoch, skip = epoch + 1, 0


def step_generator(seed, step, dev):
    """Random numbers that depend only on seed and step: restarts are exact, and every noise type
    with the same seed sees the same timesteps and the same underlying white noise."""
    return torch.Generator(device=dev).manual_seed(seed * 1_000_000 + step)


def save_atomic(obj, path):
    """Write to a temporary file first, so a disconnect cannot leave a half-written checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(path, d):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, indent=1))


def load_base_model(models_dir, dev, file="sr_base.pth"):
    """The frozen sharpening model."""
    from train_base import SwinSR
    p = Path(models_dir) / file
    if not p.exists():
        raise SystemExit(f"{p} not found: run train_base.py first")
    ck = torch.load(p, map_location=dev, weights_only=True)
    net = SwinSR(**ck["config"]).to(dev)
    net.load_state_dict(ck["model"])
    return net.eval().requires_grad_(False)


def load_base(models_dir, dev):
    """The frozen model and the standard deviation of the detail it misses."""
    net = load_base_model(models_dir, dev)
    p = Path(models_dir) / "sr_base_detail_std.json"
    if not p.exists():
        raise SystemExit(f"{p} not found: run train_base.py with --stats-only")
    st = json.loads(p.read_text())
    if st["filter"] != NOISE_SOURCE:
        raise SystemExit(f"the detail std was measured with the '{st['filter']}' filter but '{NOISE_SOURCE}' is in use now: "
                         "run train_base.py again with --stats-only")
    return net, torch.tensor(st["std"], device=dev).view(1, 3, 1, 1)
