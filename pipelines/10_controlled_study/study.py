"""Shared code for the controlled SANC study (pipeline 10).

Everything new for the 48-hour plan lives here so the original pipelines stay
untouched:

* noise generators: white, blue (Member 3's version), SANC, SANC with
  per-pixel variance normalisation (audit M1), optional axis-Nyquist radius (m1)
* a DDIM/DDPM-family sampler that can start from pure noise (terminal SNR ~ 0),
  inject *coloured* noise when eta > 0 (audit F5), or start from any x0 guess
  (start-state diagnostic E0)
* metrics: PSNR/SSIM, exposure-normalised PSNR/SSIM, mean intensity,
  Dice / IoU / boundary F1 with a fixed segmenter
* helpers for the unified-degradation metadata CSV
"""
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _bootstrap  # noqa: E402,F401  (adds the repo root to sys.path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from sanc import config as C  # noqa: E402
from sanc.metrics import per_image_dice_iou, psnr_batch, ssim_batch  # noqa: E402

BAND_CENTERS = (0.15, 0.45, 0.80)
BANDWIDTH = 0.20
NOISE_KINDS = ("white", "blue", "sanc", "sanc_norm")


# =============================================================================
# Noise
# =============================================================================
def radial_grid(H, W, device, radius="corner"):
    fy = torch.fft.fftfreq(H, device=device)
    fx = torch.fft.fftfreq(W, device=device)
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    r = torch.sqrt(xx ** 2 + yy ** 2)
    if radius == "corner":          # original SANC: divide by the diagonal corner (0.707)
        return r / (r.max() + 1e-8)
    if radius == "nyquist":         # audit m1: divide by the axis Nyquist (0.5), clip at 1
        return (r / 0.5).clamp(max=1.0)
    raise ValueError(radius)


def sanc_bands(H, W, device, radius="corner"):
    r = radial_grid(H, W, device, radius)
    g = [torch.exp(-0.5 * ((r - c) / BANDWIDTH) ** 2) for c in BAND_CENTERS]
    tot = sum(g) + 1e-8
    return [b / tot for b in g]


def standardize(x, eps=1e-8):
    return (x - x.mean(dim=(-2, -1), keepdim=True)) / (x.std(dim=(-2, -1), keepdim=True) + eps)


class SANCNoise:
    """SANC colouring.  ``pixel_normalize=True`` divides by the analytic per-pixel
    standard deviation sqrt(w(M)^T C w(M)) so every pixel has unit variance
    (audit M1); with False it reproduces ``sanc.noise.SANCNoiseColoring``."""

    def __init__(self, pixel_normalize=False, radius="corner", eps=1e-8):
        self.pixel_normalize, self.radius, self.eps = pixel_normalize, radius, eps

    def band_overlap(self, bands):
        # Var / Cov at one pixel of ifft2(fft2(z) * B_k) for white z: mean_f B_k B_l
        return torch.stack([torch.stack([(bk * bl).mean() for bl in bands]) for bk in bands])

    def __call__(self, z, M):
        H, W = z.shape[-2:]
        if M.shape[-2:] != (H, W):
            M = F.interpolate(M, size=(H, W), mode="bilinear", align_corners=False)
        M = M.clamp(0, 1)
        bands = sanc_bands(H, W, z.device, self.radius)
        Z = torch.fft.fft2(z, dim=(-2, -1))
        comps = [torch.fft.ifft2(Z * b[None, None], dim=(-2, -1)).real for b in bands]
        w = (0.55 - 0.35 * M, 0.30 * torch.ones_like(M), 0.15 + 0.35 * M)
        e = w[0] * comps[0] + w[1] * comps[1] + w[2] * comps[2]
        if self.pixel_normalize:
            Cm = self.band_overlap(bands)
            var = sum(w[k] * w[l] * Cm[k, l] for k in range(3) for l in range(3))
            e = e / var.clamp(min=1e-12).sqrt()
        return standardize(e, self.eps)


def blue_noise(z, M=None):
    """Member 3's blue noise (SANC_Member3_Evaluation_.ipynb, cell 10):
    amplitude proportional to sqrt(radial frequency), i.e. power ~ f."""
    H, W = z.shape[-2:]
    r = radial_grid(H, W, z.device, "corner")
    out = torch.fft.ifft2(torch.fft.fft2(z, dim=(-2, -1)) * torch.sqrt(r)[None, None], dim=(-2, -1)).real
    return standardize(out)


def make_noise_fn(kind, radius="corner"):
    if kind == "white":
        return lambda z, M: z
    if kind == "blue":
        return blue_noise
    if kind == "sanc":
        return SANCNoise(pixel_normalize=False, radius=radius)
    if kind == "sanc_norm":
        return SANCNoise(pixel_normalize=True, radius=radius)
    raise ValueError(f"unknown noise kind {kind}; choose from {NOISE_KINDS}")


# =============================================================================
# Sampler
# =============================================================================
@torch.no_grad()
def sample(model, low, M, noise_fn, sched, n_steps=50, eta=0.0, gen=None, clip_x0=True,
           t_start=None, x0_init=None):
    """Generalised DDIM (Song et al.) with coloured noise.

    * start: x_{t_start} = sqrt(ab) * x0_init + sqrt(1-ab) * eps_c ; x0_init=None means 0,
      i.e. pure coloured noise (correct when ab_T ~ 0, e.g. T=1000 linear).
    * eta=0: deterministic; eta=1: DDPM-like, injecting fresh noise coloured by
      ``noise_fn`` (same colouring as training) at every step.
    * clip_x0: clamp the x0 estimate to [0,1] each step and recompute eps (as in
      the interim sampler); report it if used.
    """
    model.eval()
    B, dev = low.shape[0], low.device
    t_start = sched.T - 1 if t_start is None else t_start
    ts = sorted(set(torch.linspace(t_start, 0, max(2, n_steps)).round().long().tolist()), reverse=True)

    def coloured():
        z = torch.randn(low.shape, generator=gen, device=dev) if gen is not None else torch.randn_like(low)
        return noise_fn(z, M)

    ab0 = sched.alpha_bars[t_start]
    base = torch.zeros_like(low) if x0_init is None else x0_init
    x = ab0.sqrt() * base + (1.0 - ab0).sqrt() * coloured()
    for i, t in enumerate(ts):
        eps = model(x, low, M, torch.full((B,), t, device=dev, dtype=torch.long))
        ab = sched.alpha_bars[t]
        x0 = (x - (1.0 - ab).sqrt() * eps) / ab.sqrt()
        if clip_x0:
            x0 = x0.clamp(0.0, 1.0)
            eps = (x - ab.sqrt() * x0) / (1.0 - ab).sqrt()
        if i + 1 == len(ts):
            x = x0
            break
        abp = sched.alpha_bars[ts[i + 1]]
        sigma = eta * ((1 - abp) / (1 - ab)).sqrt() * (1 - ab / abp).sqrt()
        x = abp.sqrt() * x0 + (1 - abp - sigma ** 2).clamp(min=0).sqrt() * eps
        if eta > 0:
            x = x + sigma * coloured()
    return x.clamp(0, 1)


# =============================================================================
# Classical baselines
# =============================================================================
def gain(low, g):
    return (low * g).clamp(0, 1)


def clahe(low, clip=2.0, tile=8):
    import cv2
    out = []
    for img in low.detach().cpu().numpy():
        u8 = (np.transpose(img, (1, 2, 0)) * 255).round().astype(np.uint8)
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(lab[..., 0])
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
        out.append(np.transpose(rgb, (2, 0, 1)))
    return torch.from_numpy(np.stack(out)).to(low.device)


@torch.no_grad()
def fit_gains(df, batch_size=32):
    """Least-squares global gain per dataset, fitted on the given (training) rows:
    g_d = sum(x0 * low) / sum(low^2)."""
    from sanc.data import make_loader
    num, den = {}, {}
    for b in make_loader(df, batch_size=batch_size):
        for k, d in enumerate(b["dataset"]):
            lo, x0 = b["low_light"][k], b["original"][k]
            num[d] = num.get(d, 0.0) + float((lo * x0).sum())
            den[d] = den.get(d, 0.0) + float((lo * lo).sum())
    return {d: num[d] / max(den[d], 1e-12) for d in num}


# =============================================================================
# Metrics
# =============================================================================
def exposure_normalise(out, ref):
    """Per-image least-squares gain of ``out`` onto ``ref`` (removes global exposure)."""
    g = (out * ref).sum(dim=(1, 2, 3)) / (out * out).sum(dim=(1, 2, 3)).clamp(min=1e-12)
    return (out * g[:, None, None, None]).clamp(0, 1)


def _boundary(m):
    return (m - (-F.max_pool2d(-m, 3, 1, 1))).clamp(0, 1)


def boundary_f1(pred, gt, tol=2):
    bp, bg = _boundary(pred), _boundary(gt)
    k = 2 * tol + 1
    dp, dg = F.max_pool2d(bp, k, 1, tol), F.max_pool2d(bg, k, 1, tol)
    prec = (bp * dg).sum((1, 2, 3)) / bp.sum((1, 2, 3)).clamp(min=1e-12)
    rec = (bg * dp).sum((1, 2, 3)) / bg.sum((1, 2, 3)).clamp(min=1e-12)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-12)
    return torch.where(bp.sum((1, 2, 3)) == 0, torch.zeros_like(f1), f1)


class Lpips:
    def __init__(self, device):
        try:
            import lpips
            self.fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        except Exception as e:  # optional dependency
            print("LPIPS unavailable (pip install lpips):", e)
            self.fn = None

    @torch.no_grad()
    def __call__(self, out, ref):
        if self.fn is None:
            return torch.full((out.shape[0],), float("nan"))
        return self.fn(out * 2 - 1, ref * 2 - 1).flatten()


@torch.no_grad()
def image_metrics(out, ref, mask=None, segnl=None, lpips_fn=None):
    out = out.clamp(0, 1)
    on = exposure_normalise(out, ref)
    m = {
        "PSNR": psnr_batch(out, ref), "SSIM": ssim_batch(out, ref),
        "PSNR_expnorm": psnr_batch(on, ref), "SSIM_expnorm": ssim_batch(on, ref),
        "mean_intensity": out.mean(dim=(1, 2, 3)),
    }
    if lpips_fn is not None:
        m["LPIPS"] = lpips_fn(out, ref)
    if segnl is not None and mask is not None:
        probs = segnl(out)
        d, j = per_image_dice_iou(probs, mask)
        m["SegNL_Dice"], m["SegNL_IoU"] = d, j
        m["SegNL_BF1"] = boundary_f1((probs >= 0.5).float(), (mask >= 0.5).float())
    return {k: v.detach().float().cpu().numpy() for k, v in m.items()}


def rows_from(metrics, batch, **fields):
    n = len(batch["filename"])
    return [dict(fields, dataset=batch["dataset"][k], filename=batch["filename"][k],
                 **{name: float(v[k]) for name, v in metrics.items()}) for k in range(n)]


# =============================================================================
# Bookkeeping
# =============================================================================
def stable_seed(*parts, base=C.SEED):
    return (base * 1_000_003 + zlib.crc32("/".join(map(str, parts)).encode())) % (2 ** 32)


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _rebase(p):
    """Map a path recorded under another Drive root onto $SANC_ROOT.

    Metadata CSVs store absolute paths such as
    /content/drive/MyDrive/SANC/datasets/... . If that file is missing (e.g. the
    Drive folder is called 'SANC pavithra'), point the part after 'datasets/' at
    $SANC_ROOT/datasets/. Only the location changes, never the file, so results
    are unaffected.
    """
    if not isinstance(p, str):
        return p
    s = p
    if "/datasets/" not in s or os.path.exists(s):
        return s
    cand = C.SANC_ROOT / "datasets" / s.split("/datasets/", 1)[1]
    return str(cand) if cand.exists() else s


def load_metadata(path):
    df = pd.read_csv(path)
    missing = [c for c in C.COMMON_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks columns {missing}")
    for col in ("original", "low_light", "mask"):
        df[col] = df[col].map(_rebase)
    return df


def split(df, name, drop_corrupt=True):
    out = df[df["split"].astype(str).str.lower() == name]
    if drop_corrupt:
        out = out[~out["filename"].astype(str).str.endswith(C.CORRUPT_MASK_FILENAME)]
    return out.reset_index(drop=True)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str))


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def env_info():
    return dict(commit=git_commit(), torch=torch.__version__, cuda=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                image_size=C.IMAGE_SIZE, sanc_root=str(C.SANC_ROOT), host=os.uname().nodename)
