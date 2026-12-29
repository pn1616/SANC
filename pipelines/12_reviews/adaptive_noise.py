"""Adaptive SANC (A-SANC) noise colouring - workstream 1 (Madhav).

A-SANC replaces SANC's fixed saliency weights
    w(M) = (0.55 - 0.35 M, 0.30, 0.15 + 0.35 M)
with per-pixel band weights computed from content cues of the LOW-LIGHT input
(x0 is not available at test time):

    phi(p) = (M, G, E, S)       saliency, gradient magnitude, edge density,
                                local structural complexity (local std), each in [0,1]
    s(p)   = sum_j a_j phi_j(p) with a uniform over the cues used
    w~(p)  = softmax_k( beta * d_k * (2 s(p) - 1) ),  d = (-1, 0, +1)   (low, mid, high band)
    c(p)   = |2 M(p) - 1|       saliency confidence
    w(p)   = (1 - lam c(p)) * (1/3, 1/3, 1/3) + lam c(p) * w~(p)
    eps(p) = sum_k w_k(p) (B_k * z)(p) / sqrt(w(p)^T C w(p)),   C_kl = mean_f B_k B_l

Properties (checked in ``self_test``):
  * the three SANC band filters sum to one, so uniform weights give white noise
    exactly: lam = 0, or c = 0, reproduces the white arm;
  * the denominator gives unit variance at every pixel (pixel normalisation,
    audit M1), so only the local spectrum varies, not the amplitude;
  * beta = ln(golden ratio) = 0.4812 makes s = 1 give band weights
    (0.191, 0.309, 0.500), i.e. about original SANC at M = 1 (0.20, 0.30, 0.50).

Parameters are fixed before training (not learned jointly with the denoiser:
that would change the regression target during training).

Usage: ``fn = get_noise_fn("asanc"); eps = fn(z, M, low)``.  Kinds:
    white | blue | sanc | sanc_norm          (pipeline 10, ``low`` ignored)
    asanc            cues M,G,E,S + confidence gate
    asanc_monly      cue M only + gate
    asanc_nogate     cues M,G,E,S, no gate (c = 1 everywhere)
    asanc_img        image cues G,E,S only + gate          (= A-SANC without the saliency cue)
    asanc_nograd     cues M,E,S + gate                     (without the gradient cue)
    asanc_noedge     cues M,G,S + gate                     (without the edge-density cue)
    asanc_nocomp     cues M,G,E + gate                     (without the local-complexity cue)
    powerlaw         fixed spectral weight (r + 1e-10)^-0.04, the same at every pixel and for every
                     image, renormalised to unit variance: the power-law noise of Scimeca et al.
                     (SAGD, arXiv:2510.09660) at the exponent they report as best on ImageNet-1k
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "10_controlled_study"))
import study as S  # noqa: E402  (pipeline 10 shared code; also puts the repo root on sys.path)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

BETA = math.log((1 + 5 ** 0.5) / 2)   # 0.4812
ASANC_KINDS = {
    "asanc": dict(cues=("M", "G", "E", "S"), gate=True),
    "asanc_monly": dict(cues=("M",), gate=True),
    "asanc_nogate": dict(cues=("M", "G", "E", "S"), gate=False),
    "asanc_img": dict(cues=("G", "E", "S"), gate=True),
    "asanc_nograd": dict(cues=("M", "E", "S"), gate=True),
    "asanc_noedge": dict(cues=("M", "G", "S"), gate=True),
    "asanc_nocomp": dict(cues=("M", "G", "E"), gate=True),
}
POWERLAW_ALPHA = -0.04
ALL_KINDS = tuple(S.NOISE_KINDS) + ("powerlaw",) + tuple(ASANC_KINDS)
EDGE_THRESHOLD = 0.25      # on the robust-normalised gradient magnitude


# -----------------------------------------------------------------------------
# cues
# -----------------------------------------------------------------------------
def _robust01(x, q=0.99, eps=1e-6):
    """Per-image scale to [0,1] by the q-quantile (robust to a few hot pixels)."""
    B = x.shape[0]
    hi = torch.quantile(x.reshape(B, -1).float(), q, dim=1).view(B, 1, 1, 1)
    return (x / (hi + eps)).clamp(0, 1)


def _gauss5(x, sigma=1.0):
    ax = torch.arange(5, device=x.device, dtype=x.dtype) - 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :])[None, None]
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), k)


def window_size(H):
    """9 px at 128, 17 px at 256 (same physical fraction of the image)."""
    return 2 * max(1, round(4 * H / 128)) + 1


def compute_cues(low, M):
    """Cue maps (B,1,H,W) in [0,1] from the low-light image and the saliency map."""
    H = low.shape[-2]
    gray = (0.299 * low[:, 0:1] + 0.587 * low[:, 1:2] + 0.114 * low[:, 2:3])
    gray = _gauss5(_robust01(gray))                      # brightness-normalised, denoised
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=low.device, dtype=low.dtype)
    gp = F.pad(gray, (1, 1, 1, 1), mode="reflect")
    gx, gy = F.conv2d(gp, kx[None, None]), F.conv2d(gp, kx.t()[None, None])
    G = _robust01(torch.sqrt(gx ** 2 + gy ** 2 + 1e-12))
    k = window_size(H)
    pool = lambda t: F.avg_pool2d(F.pad(t, (k // 2,) * 4, mode="reflect"), k, 1)  # noqa: E731
    E = _robust01(pool((G > EDGE_THRESHOLD).float()))
    S_ = _robust01(torch.sqrt((pool(gray ** 2) - pool(gray) ** 2).clamp(min=0) + 1e-12))
    if M.shape[-2:] != low.shape[-2:]:
        M = F.interpolate(M, size=low.shape[-2:], mode="bilinear", align_corners=False)
    M = M.clamp(0, 1)
    return {"M": M, "G": G, "E": E, "S": S_, "c": (2 * M - 1).abs()}


# -----------------------------------------------------------------------------
# noise
# -----------------------------------------------------------------------------
class AdaptiveSANCNoise:
    def __init__(self, cues=("M", "G", "E", "S"), gate=True, lam=1.0, beta=BETA, radius="corner",
                 eps=1e-8):
        self.cues, self.gate, self.lam, self.beta, self.radius, self.eps = cues, gate, lam, beta, radius, eps

    def weights(self, M, low):
        """Band weights (3 tensors B,1,H,W summing to 1) and the cue maps."""
        cue = compute_cues(low, M)
        s = sum(cue[c] for c in self.cues) / len(self.cues)
        logits = torch.cat([-self.beta * (2 * s - 1), torch.zeros_like(s), self.beta * (2 * s - 1)], dim=1)
        wt = torch.softmax(logits, dim=1)
        conf = cue["c"] if self.gate else torch.ones_like(s)
        a = (self.lam * conf).clamp(0, 1)
        w = (1 - a) / 3.0 + a * wt
        return [w[:, k:k + 1] for k in range(3)], cue

    def __call__(self, z, M, low):
        if low is None:
            raise ValueError("A-SANC needs the low-light image: call fn(z, M, low)")
        H, W = z.shape[-2:]
        if low.shape[-2:] != (H, W):
            low = F.interpolate(low, size=(H, W), mode="bilinear", align_corners=False)
        w, _ = self.weights(M, low)
        bands = S.sanc_bands(H, W, z.device, self.radius)
        Z = torch.fft.fft2(z, dim=(-2, -1))
        comps = [torch.fft.ifft2(Z * b[None, None], dim=(-2, -1)).real for b in bands]
        e = sum(w[k] * comps[k] for k in range(3))
        Cm = torch.stack([torch.stack([(bk * bl).mean() for bl in bands]) for bk in bands])
        var = sum(w[k] * w[l] * Cm[k, l] for k in range(3) for l in range(3))
        e = e / var.clamp(min=1e-12).sqrt()
        return S.standardize(e, self.eps)


def powerlaw_noise(z, alpha=POWERLAW_ALPHA):
    """Global power-law colouring; r is in cycles per pixel (np.fft.fftfreq grid), DC kept finite by 1e-10."""
    H, W = z.shape[-2:]
    fy, fx = torch.fft.fftfreq(H, device=z.device), torch.fft.fftfreq(W, device=z.device)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    out = torch.fft.ifft2(torch.fft.fft2(z, dim=(-2, -1)) * (r + 1e-10) ** alpha, dim=(-2, -1)).real
    return S.standardize(out)


def method_label(meta):
    """Name used in every CSV; exposure-augmented models get their own name so they are never pooled
    with models trained on the fixed degradation."""
    name = LABEL[meta["noise"]]
    return f"ExpAug {name}" if meta.get("exposure_aug") else name


def get_noise_fn(kind, radius="corner"):
    """Callable ``fn(z, M, low=None)`` for every noise kind (old and new)."""
    if kind in ASANC_KINDS:
        return AdaptiveSANCNoise(radius=radius, **ASANC_KINDS[kind])
    if kind == "powerlaw":
        return lambda z, M, low=None: powerlaw_noise(z)
    base = S.make_noise_fn(kind, radius)
    return lambda z, M, low=None: base(z, M)


LABEL = {"white": "White noise", "blue": "Blue noise", "sanc": "SANC", "sanc_norm": "SANC (pixel-normalised)",
         "asanc": "A-SANC", "asanc_monly": "A-SANC (M only)", "asanc_nogate": "A-SANC w/o gate",
         "asanc_img": "A-SANC w/o saliency", "asanc_nograd": "A-SANC w/o gradient",
         "asanc_noedge": "A-SANC w/o edge density", "asanc_nocomp": "A-SANC w/o complexity",
         "powerlaw": "Power-law noise"}


# -----------------------------------------------------------------------------
# checks (CPU, seconds):  python pipelines/12_reviews/adaptive_noise.py
# -----------------------------------------------------------------------------
def self_test(H=64, n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(H), indexing="ij")
    disc = (((yy - H / 2) ** 2 + (xx - H / 2) ** 2) < (H / 4) ** 2).float()[None, None]
    low = (0.1 + 0.1 * disc + 0.02 * torch.sin(xx / 2.0)[None, None]).repeat(n, 3, 1, 1)
    low = (low + 0.01 * torch.randn(low.shape, generator=g)).clamp(0, 1)
    M = disc.repeat(n, 1, 1, 1) * 0.9 + 0.05
    z = torch.randn(n, 3, H, H, generator=g)
    out = {}
    # 1. lam = 0 -> white
    e0 = AdaptiveSANCNoise(lam=0.0)(z, M, low)
    out["lam0_vs_white_maxdiff"] = float((e0 - S.standardize(z)).abs().max())
    # 2. unit per-pixel variance before standardisation (salient vs background)
    a = AdaptiveSANCNoise()
    e = a(z, M, low)
    v = e.var(dim=(0, 1))
    m = disc[0, 0].bool()
    out["asanc_var_ratio_salient_bg"] = float(v[m].mean() / v[~m].mean())
    sanc = S.SANCNoise(pixel_normalize=False)(z, M)
    vs = sanc.var(dim=(0, 1))
    out["sanc_var_ratio_salient_bg"] = float(vs[m].mean() / vs[~m].mean())
    # 3. beta: s = 1 weights
    wt = torch.softmax(torch.tensor([-BETA, 0.0, BETA]), 0)
    out["weights_at_s1"] = [round(float(x), 3) for x in wt]
    # 4. M-only A-SANC vs fixed SANC weights at M = 0.95 (reported, not assumed equal)
    w, cue = AdaptiveSANCNoise(cues=("M",), gate=True).weights(M, low)
    k = (M[0, 0] > 0.9)
    wa = [float(wi[0, 0][k].mean()) for wi in w]
    mm = float(M[0, 0][k].mean())
    out["monly_weights_salient"] = [round(x, 3) for x in wa]
    out["sanc_weights_salient"] = [round(0.55 - 0.35 * mm, 3), 0.30, round(0.15 + 0.35 * mm, 3)]
    # 5. high-band energy higher in salient region than background (spectral shaping works)
    hp = e - F.avg_pool2d(F.pad(e, (1, 1, 1, 1), mode="reflect"), 3, 1)
    he = hp.pow(2).mean(dim=(0, 1))
    out["highfreq_energy_ratio_salient_bg"] = float(he[m].mean() / he[~m].mean())
    return out


if __name__ == "__main__":
    import json
    r = self_test()
    print(json.dumps(r, indent=1))
    assert r["lam0_vs_white_maxdiff"] < 1e-4, "lam=0 must equal white noise"
    assert abs(r["asanc_var_ratio_salient_bg"] - 1) < 0.08, "A-SANC must have ~unit variance everywhere"
    assert r["highfreq_energy_ratio_salient_bg"] > 1.05, "salient region should get more high-frequency noise"
    print("adaptive_noise self-test PASSED")
