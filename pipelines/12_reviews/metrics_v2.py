"""Extended metrics - workstream 3 (Meghna).  Integration point I3: every
method (diffusion arms, classical and published baselines) is scored by
``score(out, ref, mask, segnl, lpips_fn)`` so that all rows are comparable.

Kept from pipeline 10 (identical code, ``study.image_metrics``):
    PSNR, SSIM, PSNR_expnorm, SSIM_expnorm, LPIPS, mean_intensity,
    SegNL_Dice, SegNL_IoU, SegNL_BF1 (2 px tolerance)
New, image fidelity (enhanced vs well-lit reference):
    MS_SSIM   4 scales (weights 0.0448, 0.2856, 0.3001, 0.2363 renormalised), 11x11
              Gaussian window sigma 1.5, valid filtering. 4 scales because the 5-scale
              version needs >= 176 px (11 px at the coarsest scale); 128x128 images
              allow 4. Same definition at 128 and 256, so it is comparable across sizes.
    MS_SSIM5  standard 5 scales; only when the image side is >= 176 px (NaN at 128).
    GMSD      gradient magnitude similarity deviation (lower is better), luminance in
              0..255, 2x2 average + downsample, Prewitt / 3, c = 170.
    EPI       edge preservation index: correlation of the 3x3-Laplacian responses of
              enhanced and reference luminance (1 = edges fully preserved).
New, structure (SegNL mask of the enhanced image vs ground-truth mask):
    SegNL_BIoU     Boundary IoU, boundary band width d = round(0.02 * image diagonal)
                   (3x3 erosion iterated d times, zero padding, as in the reference code)
    SegNL_HD95     95th-percentile symmetric Hausdorff distance in pixels
                   (max of the two directed 95th percentiles). If exactly one of the two
                   masks is empty the value is the image diagonal and SegNL_empty = 1;
                   both empty -> 0.
Check against reference implementations with ``python metrics_v2.py --check``.
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "10_controlled_study"))
import study as S  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy import ndimage  # noqa: E402

from sanc.metrics import per_image_dice_iou  # noqa: E402

MS_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


# -----------------------------------------------------------------------------
# MS-SSIM
# -----------------------------------------------------------------------------
def _gauss_win(size=11, sigma=1.5, device="cpu", dtype=torch.float32):
    ax = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return g


def _ssim_cs(x, y, win, data_range=1.0):
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    c = x.shape[1]
    wh = win.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    wv = win.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    filt = lambda t: F.conv2d(F.conv2d(t, wh, groups=c), wv, groups=c)  # noqa: E731  (valid)
    mx, my = filt(x), filt(y)
    sxx, syy, sxy = filt(x * x) - mx ** 2, filt(y * y) - my ** 2, filt(x * y) - mx * my
    cs = (2 * sxy + C2) / (sxx + syy + C2)
    ssim = ((2 * mx * my + C1) / (mx ** 2 + my ** 2 + C1)) * cs
    return ssim.mean(dim=(1, 2, 3)), cs.mean(dim=(1, 2, 3))


def ms_ssim(x, y, scales=4, win_size=11):
    """Per-image MS-SSIM (Wang, Simoncelli, Bovik 2003) for images in [0,1]."""
    if min(x.shape[-2:]) < win_size * 2 ** (scales - 1):
        return torch.full((x.shape[0],), float("nan"), device=x.device)
    w = torch.tensor(MS_WEIGHTS[:scales], device=x.device, dtype=x.dtype)
    w = w / w.sum()
    win = _gauss_win(win_size, 1.5, x.device, x.dtype)
    vals = []
    for s in range(scales):
        ssim, cs = _ssim_cs(x, y, win)
        vals.append(torch.relu(ssim if s == scales - 1 else cs))
        if s < scales - 1:
            x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
    v = torch.stack(vals, dim=0)                     # scales x B
    return torch.prod(v ** w[:, None], dim=0)


# -----------------------------------------------------------------------------
# GMSD, EPI
# -----------------------------------------------------------------------------
def _lum255(x):
    return 255.0 * (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def gmsd(out, ref, c=170.0):
    """Xue, Zhang, Mou, Bovik (2014). Lower is better."""
    a, b = F.avg_pool2d(_lum255(out), 2), F.avg_pool2d(_lum255(ref), 2)
    px = torch.tensor([[1., 0., -1.], [1., 0., -1.], [1., 0., -1.]], device=out.device, dtype=out.dtype) / 3.0
    k = torch.stack([px, px.t()])[:, None]
    ga, gb = F.conv2d(a, k), F.conv2d(b, k)        # valid
    ma, mb = ga.pow(2).sum(1).sqrt(), gb.pow(2).sum(1).sqrt()
    gms = (2 * ma * mb + c) / (ma ** 2 + mb ** 2 + c)
    return gms.flatten(1).std(dim=1, unbiased=False)


def epi(out, ref, eps=1e-12):
    """Edge preservation index: correlation of Laplacian responses."""
    lap = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device=out.device, dtype=out.dtype)[None, None]
    a, b = F.conv2d(_lum255(out), lap), F.conv2d(_lum255(ref), lap)
    a = a - a.mean(dim=(1, 2, 3), keepdim=True)
    b = b - b.mean(dim=(1, 2, 3), keepdim=True)
    return (a * b).sum((1, 2, 3)) / ((a * a).sum((1, 2, 3)) * (b * b).sum((1, 2, 3)) + eps).sqrt()


# -----------------------------------------------------------------------------
# Boundary IoU, HD95 (numpy, per image)
# -----------------------------------------------------------------------------
def _boundary_band(m, d):
    m8 = m.astype(np.uint8)
    pad = cv2.copyMakeBorder(m8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ero = cv2.erode(pad, np.ones((3, 3), np.uint8), iterations=d)[1:-1, 1:-1]
    return (m8 - ero).astype(bool)


def boundary_iou(pred, gt, ratio=0.02):
    """Cheng, Girshick, Dollar, Berg, Kirillov (CVPR 2021)."""
    h, w = gt.shape
    d = max(1, int(round(ratio * math.hypot(h, w))))
    bp, bg = _boundary_band(pred, d), _boundary_band(gt, d)
    union = (bp | bg).sum()
    return 1.0 if union == 0 else float((bp & bg).sum() / union)


def _contour(m):
    m8 = m.astype(np.uint8)
    return m8.astype(bool) & ~cv2.erode(m8, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                                        borderValue=0).astype(bool)


def hd95(pred, gt):
    """Returns (hd95_px, empty_flag)."""
    h, w = gt.shape
    if not pred.any() and not gt.any():
        return 0.0, 0
    if not pred.any() or not gt.any():
        return float(math.hypot(h, w)), 1
    cp, cg = _contour(pred), _contour(gt)
    dt_g = ndimage.distance_transform_edt(~cg)
    dt_p = ndimage.distance_transform_edt(~cp)
    return float(max(np.percentile(dt_g[cp], 95), np.percentile(dt_p[cg], 95))), 0


# -----------------------------------------------------------------------------
# one call for everything
# -----------------------------------------------------------------------------
@torch.no_grad()
def score(out, ref, mask=None, segnl=None, lpips_fn=None):
    out = out.clamp(0, 1)
    m = S.image_metrics(out, ref, None, None, lpips_fn)          # PSNR, SSIM, exp-norm, LPIPS, mean
    m["MS_SSIM"] = ms_ssim(out, ref, 4).cpu().numpy()
    m["MS_SSIM5"] = ms_ssim(out, ref, 5).cpu().numpy()
    m["GMSD"] = gmsd(out, ref).cpu().numpy()
    m["EPI"] = epi(out, ref).cpu().numpy()
    if segnl is not None and mask is not None:
        probs = segnl(out)
        d, j = per_image_dice_iou(probs, mask)
        m["SegNL_Dice"], m["SegNL_IoU"] = d.cpu().numpy(), j.cpu().numpy()
        pb, gb = (probs >= 0.5).float(), (mask >= 0.5).float()
        m["SegNL_BF1"] = S.boundary_f1(pb, gb).cpu().numpy()
        P, G = pb[:, 0].cpu().numpy().astype(bool), gb[:, 0].cpu().numpy().astype(bool)
        m["SegNL_BIoU"] = np.array([boundary_iou(p, g) for p, g in zip(P, G)])
        hd = [hd95(p, g) for p, g in zip(P, G)]
        m["SegNL_HD95"] = np.array([h for h, _ in hd])
        m["SegNL_empty"] = np.array([e for _, e in hd])
    return {k: np.asarray(v, dtype=np.float64) for k, v in m.items()}


METRICS = ["PSNR", "PSNR_expnorm", "SSIM", "SSIM_expnorm", "MS_SSIM", "MS_SSIM5", "LPIPS", "GMSD", "EPI",
           "mean_intensity", "SegNL_Dice", "SegNL_IoU", "SegNL_BF1", "SegNL_BIoU", "SegNL_HD95"]
LOWER_BETTER = {"LPIPS", "GMSD", "SegNL_HD95"}


def check():
    """Compare against reference implementations where they are installed."""
    torch.manual_seed(0)
    x = torch.rand(2, 3, 192, 192)
    y = (x + 0.1 * torch.randn_like(x)).clamp(0, 1)
    print("identical images: MS_SSIM", ms_ssim(x, x, 4).tolist(), "GMSD", gmsd(x, x).tolist(),
          "EPI", epi(x, x).tolist())
    try:
        from pytorch_msssim import ms_ssim as ref_ms
        w4 = [v / sum(MS_WEIGHTS[:4]) for v in MS_WEIGHTS[:4]]
        r = ref_ms(x, y, data_range=1.0, size_average=False, win_size=11, weights=w4)
        print("MS-SSIM 4 scales: ours", ms_ssim(x, y, 4).tolist(), "pytorch_msssim", r.tolist())
    except Exception as e:
        print("pytorch_msssim not available for cross-check:", e)
    try:
        import piq
        print("GMSD: ours", gmsd(x, y).tolist(), "piq", piq.gmsd(x, y, reduction="none").tolist())
    except Exception as e:
        print("piq not available for cross-check:", e)
    g = np.zeros((128, 128), bool); g[30:90, 30:90] = True
    p = np.zeros_like(g); p[34:94, 30:90] = True
    print("shift 4px: BIoU", round(boundary_iou(p, g), 3), "HD95", hd95(p, g), "(expect HD95 = 4)")
    try:
        from monai.metrics import compute_hausdorff_distance
        t = lambda a: torch.from_numpy(a)[None, None].float()  # noqa: E731
        print("MONAI HD95", compute_hausdorff_distance(t(p), t(g), percentile=95).item())
    except Exception as e:
        print("MONAI not available for cross-check:", e)


if __name__ == "__main__":
    check()
