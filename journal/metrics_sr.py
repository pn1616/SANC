"""Metrics for the super-resolution paper (adapted from pipelines/12_reviews/metrics_v2.py).

score(out, hr) takes two batches (B,3,H,W) of reflectance in R,G,B order and returns one value per image:

  PSNR       both images clipped to 0-1, data range 1 (dB, higher is better; capped at 100)
  SSIM       11x11 Gaussian window, sigma 1.5, on clip(x / 0.3, 0, 1) (higher is better)
  LPIPS      AlexNet, on the same stretched images moved to -1..1 (lower is better)
  SAM        spectral angle between the R,G,B vectors, mean over pixels, degrees (lower is better)
  ERR_high   RMS error above the cutoff frequency (lower is better)   } only once Madhav's
  ERR_low    RMS error below the cutoff frequency (lower is better)   } highpass() is available

The 0.3 stretch is fixed for every image and method. Satellite reflectance is dark, and without it
SSIM is close to 1 for almost anything. Do not change it after seeing results.

    python metrics_sr.py        # self-check
"""
from pathlib import Path

import torch
import torch.nn.functional as F

STRETCH = 0.3
METRICS = ["PSNR", "SSIM", "LPIPS", "SAM", "ERR_high", "ERR_low"]
LOWER_BETTER = {"LPIPS", "SAM", "ERR_high", "ERR_low"}
DECIMALS = {"PSNR": 2, "SSIM": 4, "LPIPS": 4, "SAM": 2, "ERR_high": 5, "ERR_low": 5}


def stretch(x):
    return (x / STRETCH).clamp(0, 1)


def psnr(out, hr):
    mse = (out.clamp(0, 1) - hr.clamp(0, 1)).pow(2).mean(dim=(1, 2, 3))
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def ssim(x, y, C1=0.01 ** 2, C2=0.03 ** 2):
    c = x.shape[1]
    g = torch.exp(-((torch.arange(11, device=x.device) - 5).float() ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    W = (g[:, None] @ g[None, :]).expand(c, 1, 11, 11).to(x.dtype)
    f = lambda z: F.conv2d(z, W, groups=c)  # noqa: E731
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return m.mean(dim=(1, 2, 3))


def spectral_angle(out, hr):
    a, b = out.clamp(min=0).double(), hr.clamp(min=0).double()
    na, nb = a.norm(dim=1), b.norm(dim=1)
    cos = (a * b).sum(1) / (na * nb).clamp_min(1e-12)
    ang = torch.rad2deg(torch.acos(cos.clamp(-1, 1)))
    ok = nb > 1e-4                                   # the angle is undefined where the real image is black
    return (ang * ok).sum(dim=(1, 2)) / ok.sum(dim=(1, 2)).clamp_min(1)


def make_lpips(device="cpu", **kw):
    import lpips                                     # pip install lpips
    # Newer PyTorch refuses the old file format of the small weight file inside the lpips package,
    # so it is loaded here directly. It is the package's own file, not a download.
    net = lpips.LPIPS(net="alex", pretrained=False, verbose=False, **kw)
    path = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
    missing, extra = net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=False)
    if extra or any(k.startswith("lin") and not k.startswith("lins.") for k in missing):
        raise RuntimeError("the LPIPS weights did not load completely")
    net = net.to(device).eval()
    return lambda x, y: net(x * 2 - 1, y * 2 - 1).flatten()


def find_highpass():
    """Madhav's filter: highpass(x) in sr_noise.py, taking and returning a (B,3,H,W) tensor."""
    try:
        from sr_noise import highpass
        return highpass
    except ImportError:
        return None


@torch.no_grad()
def score(out, hr, lpips_fn=None, highpass=None):
    out, hr = out.float(), hr.float()
    if out.shape != hr.shape:
        raise ValueError(f"different shapes: {tuple(out.shape)} and {tuple(hr.shape)}")
    if not torch.isfinite(out).all():
        raise ValueError("the output contains NaN or infinite values")
    so, sh = stretch(out), stretch(hr)
    m = {"PSNR": psnr(out, hr), "SSIM": ssim(so, sh), "SAM": spectral_angle(out, hr)}
    if lpips_fn is not None:
        m["LPIPS"] = lpips_fn(so, sh)
    if highpass is not None:
        e = out - hr
        hi = highpass(e)
        m["ERR_high"] = hi.pow(2).mean(dim=(1, 2, 3)).sqrt()
        m["ERR_low"] = (e - hi).pow(2).mean(dim=(1, 2, 3)).sqrt()
    return {k: v.detach().float().cpu().numpy() for k, v in m.items()}


def check(lpips_fn=None):
    torch.manual_seed(0)
    x = F.interpolate(torch.rand(4, 3, 16, 16), size=128, mode="bicubic", align_corners=False).clamp(0.02, 1) * 0.3
    same = score(x, x, lpips_fn)
    assert (same["PSNR"] > 99).all() and (same["SSIM"] > 0.9999).all() and (same["SAM"] < 1e-3).all()
    assert (score(x * 1.2, x)["SAM"] < 1e-3).all()                        # brighter, same colour: angle 0
    red = torch.zeros(1, 3, 32, 32); red[:, 0] = 0.1
    green = torch.zeros(1, 3, 32, 32); green[:, 1] = 0.1
    assert abs(score(red, green)["SAM"][0] - 90) < 1e-3                   # red against green: 90 degrees
    assert abs(score(x * 0 + 0.2, x * 0 + 0.1)["PSNR"][0] - 20) < 1e-3    # error 0.1 everywhere: 20 dB
    a, b = score(x + 0.005 * torch.randn_like(x), x, lpips_fn), score(x + 0.02 * torch.randn_like(x), x, lpips_fn)
    assert (a["PSNR"] > b["PSNR"]).all() and (a["SSIM"] > b["SSIM"]).all()
    if lpips_fn is not None:
        assert (abs(same["LPIPS"]) < 1e-5).all() and a["LPIPS"].mean() < b["LPIPS"].mean()
    print("metrics OK" + ("" if lpips_fn else " (LPIPS not checked)"))


if __name__ == "__main__":
    try:
        fn = make_lpips()
    except Exception as e:
        print("LPIPS could not be loaded:", e)
        fn = None
    check(fn)
