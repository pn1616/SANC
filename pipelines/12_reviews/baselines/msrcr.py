"""MSRCR - multi-scale Retinex with colour restoration (classical Retinex baseline).

Jobson, Rahman, Woodell, "A multiscale retinex for bridging the gap between
color images and the human observation of scenes", IEEE TIP 6(7), 1997.
[verify the citation details against the published paper before citing]

Parameters are the commonly used defaults, fixed before seeing any result:
  scales sigma = (15, 80, 250) px, equal weights; colour restoration alpha = 125,
  beta = 46; gain G = 192, offset b = -30; then a per-channel "simplest colour
  balance" stretch clipping 1% at each end.  No training, no tuning on test data.
Scales are given for the native pixel grid; we keep them fixed at 128 and 256
(``--scale-sigmas`` would rescale them with image size; off by default).
"""
import cv2
import numpy as np
import torch

SIGMAS = (15, 80, 250)
ALPHA, BETA, GAIN, OFFSET, CLIP = 125.0, 46.0, 192.0, -30.0, 0.01


def _msrcr_np(img, sigmas=SIGMAS):
    """img: HxWx3 float in [0,255] -> uint8."""
    img = img.astype(np.float64) + 1.0
    retinex = np.zeros_like(img)
    for s in sigmas:
        blur = cv2.GaussianBlur(img, (0, 0), s)
        retinex += np.log10(img) - np.log10(blur)
    retinex /= len(sigmas)
    crf = BETA * (np.log10(ALPHA * img) - np.log10(img.sum(axis=2, keepdims=True)))
    out = GAIN * (retinex * crf + OFFSET)
    res = np.empty_like(out)
    for c in range(3):                                   # simplest colour balance
        lo, hi = np.quantile(out[..., c], [CLIP, 1 - CLIP])
        res[..., c] = np.clip((out[..., c] - lo) / max(hi - lo, 1e-12), 0, 1)
    return res


def msrcr(low, sigmas=SIGMAS):
    """Batch tensor (B,3,H,W) in [0,1] -> enhanced tensor in [0,1]."""
    out = []
    for im in low.detach().cpu().numpy():
        out.append(np.transpose(_msrcr_np(np.transpose(im, (1, 2, 0)) * 255.0, sigmas), (2, 0, 1)))
    return torch.from_numpy(np.stack(out).astype(np.float32)).to(low.device)
