"""Real low-light images: enhance with every method and score (Riduvarshini).

Two modes, reported in SEPARATE tables (never pooled with the synthetic results):

  unpaired  --images DIR        real dark frames with no reference (e.g. Kvasir-Capsule,
                                HyperKvasir / EAD under-exposed frames, EyeQ fundus).
                                Frames are selected by a fixed rule BEFORE any model is run:
                                mean luminance (0..1) < --max-luma (default 0.25), then the
                                first --n files in sorted order. The list is saved.
  paired    --low DIR --ref DIR external pairs with matching file names (e.g. Endo4IE
                                under-exposed, whose dark images are CycleGAN-generated from
                                real frames - describe them as such).

All models were trained on synthetic degradations of Kvasir-SEG / ORIGA / HAM10000,
so this is a zero-shot domain-shift test.

No-reference metrics (unpaired; also reported in paired mode):
  mean_luma        mean luminance of the output
  entropy          Shannon entropy of the 8-bit luminance histogram (bits)
  LOE              lightness-order error vs the input (Wang et al. 2013), on a 50x50
                   downsample of max(R,G,B); lower = illumination order better kept
  EPI_input        Laplacian correlation between output and input (structure kept)
  noise_amp        relative high-pass noise in flat input regions, output / input,
                   each divided by its mean luminance (lower = less noise amplified)
  NIQE, BRISQUE    via pyiqa if installed (natural-image models: weak evidence here)
Paired mode adds PSNR, SSIM, MS_SSIM, LPIPS, GMSD, EPI vs the reference.

Usage:
    python pipelines/12_reviews/real_eval/run_real.py --images /content/kvasir_capsule_frames \
        --saliency-ckpt $M/saliency_unified.pth --models $M/rev_white_T1000_s42.pth $MR/rev_asanc_128_T1000_s42.pth \
        --zerodce-repo /content/zdce/Zero-DCE++ --zerodce-ckpt $MR/zerodce/zerodce_pp_128_s42.pth \
        --size 128 --n 200 --out $RR/real_unpaired_kvasir_capsule.csv --save-dir $RR/real_outputs
"""
import os
import sys

if "--size" in sys.argv:
    os.environ["SANC_IMAGE_SIZE"] = sys.argv[sys.argv.index("--size") + 1]

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import adaptive_noise as A  # noqa: E402
import metrics_v2 as MV  # noqa: E402
import study as S  # noqa: E402
from baselines.msrcr import msrcr  # noqa: E402
from sanc.diffusion import DiffusionSchedule  # noqa: E402
from sanc.models import load_reverse_model, load_saliency_model  # noqa: E402

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load(p, size):
    im = Image.open(p).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)


def luma(x):
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def select_unpaired(folder, max_luma, n, size, per_video=None):
    """per_video caps the frames taken from one video (Kvasir-Capsule names are <video id>_<frame>.jpg):
    without it, the first 200 dark frames come almost entirely from two videos."""
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXT)
    keep, count = [], {}
    for p in files:
        vid = p.stem.rsplit("_", 1)[0]
        if per_video and count.get(vid, 0) >= per_video:
            continue
        if float(luma(load(p, size)[None]).mean()) < max_luma:
            keep.append(p)
            count[vid] = count.get(vid, 0) + 1
        if len(keep) >= n:
            break
    return keep


def loe(inp, out, side=50):
    a = F.interpolate(inp.max(1, keepdim=True)[0], size=(side, side), mode="area").flatten(1)
    b = F.interpolate(out.max(1, keepdim=True)[0], size=(side, side), mode="area").flatten(1)
    res = []
    for x, y in zip(a, b):
        ox, oy = x[:, None] >= x[None, :], y[:, None] >= y[None, :]
        res.append((ox ^ oy).float().sum(1).mean())
    return torch.stack(res)


def entropy(out):
    res = []
    for y in (luma(out) * 255).round().clamp(0, 255).long():
        h = torch.bincount(y.flatten(), minlength=256).float()
        p = h[h > 0] / h.sum()
        res.append(-(p * p.log2()).sum())
    return torch.stack(res)


def noise_amp(inp, out, frac=0.3):
    li, lo = luma(inp)[:, None], luma(out)[:, None]
    sm = lambda t: F.avg_pool2d(F.pad(t, (1, 1, 1, 1), mode="reflect"), 3, 1)  # noqa: E731
    gi = (F.pad(sm(li), (0, 1, 0, 0), mode="replicate").diff(dim=3).abs()
          + F.pad(sm(li), (0, 0, 0, 1), mode="replicate").diff(dim=2).abs())
    res = []
    for k in range(inp.shape[0]):
        thr = torch.quantile(gi[k].flatten(), frac)
        flat = gi[k] <= thr
        hi_i, hi_o = (li[k] - sm(li[k:k + 1])[0]), (lo[k] - sm(lo[k:k + 1])[0])
        ri = hi_i[flat].std() / (li[k].mean() + 1e-6)
        ro = hi_o[flat].std() / (lo[k].mean() + 1e-6)
        res.append(ro / (ri + 1e-12))
    return torch.stack(res)


class NR:
    def __init__(self, dev):
        self.fns = {}
        try:
            import pyiqa
            for n in ("niqe", "brisque"):
                self.fns[n.upper()] = pyiqa.create_metric(n, device=dev)
        except Exception as e:
            print("pyiqa unavailable (pip install pyiqa) - NIQE/BRISQUE skipped:", e)

    def __call__(self, out):
        return {k: f(out).flatten().cpu().numpy() for k, f in self.fns.items()}


@torch.no_grad()
def nr_metrics(inp, out, nr):
    m = {"mean_luma": luma(out).mean((1, 2)), "entropy": entropy(out), "LOE": loe(inp, out),
         "EPI_input": MV.epi(out, inp), "noise_amp": noise_amp(inp, out)}
    m = {k: v.cpu().numpy() for k, v in m.items()}
    m.update(nr(out))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=None)
    ap.add_argument("--low", default=None)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--max-luma", type=float, default=0.25)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--per-video", type=int, default=None, help="at most this many frames per video")
    ap.add_argument("--saliency-ckpt", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--zerodce-repo", default=None)
    ap.add_argument("--zerodce-ckpt", default=None)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dataset-name", default="real")
    ap.add_argument("--match-exposure", type=float, default=None,
                    help="test-time input rescaling for the diffusion models only: scale each input so that its mean "
                         "equals this value (0.084 = mean of our training inputs). Metrics still use the original input")
    ap.add_argument("--save-dir", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = S.device()
    torch.manual_seed(0)

    if args.images:
        files = select_unpaired(args.images, args.max_luma, args.n, args.size, args.per_video)
        pairs = [(p, None) for p in files]
        mode = "unpaired"
    else:
        lows = sorted(p for p in Path(args.low).rglob("*") if p.suffix.lower() in EXT)
        refs = {p.stem: p for p in Path(args.ref).rglob("*") if p.suffix.lower() in EXT}
        pairs = [(p, refs[p.stem]) for p in lows if p.stem in refs][: args.n]
        mode = "paired"
    if not pairs:
        raise SystemExit("no images selected")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"file": [str(p) for p, _ in pairs]}).to_csv(Path(args.out).with_suffix(".filelist.csv"),
                                                               index=False)
    print(f"{mode}: {len(pairs)} images" + (f" (rule: mean luma < {args.max_luma}, sorted, first {args.n})" if mode == "unpaired" else ""))

    sal = load_saliency_model(args.saliency_ckpt, dev, return_probs=True)
    nr, lp = NR(dev), S.Lpips(dev)
    methods = {"Low-light input": lambda low, M, bi: low, "Brightness x1.8": lambda low, M, bi: S.gain(low, 1.8),
               "CLAHE": lambda low, M, bi: S.clahe(low), "MSRCR": lambda low, M, bi: msrcr(low)}
    if args.zerodce_repo and args.zerodce_ckpt:
        from baselines.zero_dce_pp import import_official
        zmodel, _ = import_official(args.zerodce_repo)
        znet = zmodel.enhance_net_nopool(1).to(dev)
        znet.load_state_dict(torch.load(args.zerodce_ckpt, map_location=dev, weights_only=False)["model"])
        znet.eval()
        methods["Zero-DCE++"] = lambda low, M, bi: znet(low)[0].clamp(0, 1)
    for path in args.models:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck["meta"]
        rev = load_reverse_model(path, dev, verbose=False)
        sched = DiffusionSchedule(T=meta.get("T", 1000), device=dev)
        nf = A.get_noise_fn(meta["noise"])

        def run(low, M, bi, rev=rev, sched=sched, nf=nf):
            gen = torch.Generator(device=dev).manual_seed(bi)
            if args.match_exposure:
                low = (low * (args.match_exposure / low.mean((1, 2, 3), keepdim=True).clamp(min=1e-6))).clamp(0, 1)
                with torch.no_grad():
                    M = sal(low)
            return S.sample(rev, low, M, lambda z, MM: nf(z, MM, low), sched, n_steps=args.steps, eta=args.eta,
                            gen=gen)
        methods[f"{A.method_label(meta)} (eta={args.eta:g}) s{meta.get('seed')}"] = run

    rows = []
    for bi in range(0, len(pairs), args.batch_size):
        chunk = pairs[bi:bi + args.batch_size]
        low = torch.stack([load(p, args.size) for p, _ in chunk]).to(dev)
        ref = torch.stack([load(r, args.size) for _, r in chunk]).to(dev) if mode == "paired" else None
        with torch.no_grad():
            M = sal(low)
        for name, fn in methods.items():
            with torch.no_grad():
                out = fn(low, M, bi).clamp(0, 1)
            m = nr_metrics(low, out, nr)
            if ref is not None:
                full = MV.score(out, ref, None, None, lp)
                m.update({k: full[k] for k in ("PSNR", "SSIM", "MS_SSIM", "LPIPS", "GMSD", "EPI")})
            for k, (p, _) in enumerate(chunk):
                rows.append(dict(method=name, mode=mode, dataset=args.dataset_name, filename=p.name, size=args.size,
                                 **{kk: float(v[k]) for kk, v in m.items()}))
                if args.save_dir:
                    q = Path(args.save_dir) / name.replace(" ", "_").replace("/", "_") / (p.stem + ".png")
                    q.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray((out[k].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(q)
        print(f"{min(bi + args.batch_size, len(pairs))}/{len(pairs)}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(args.out, index=False)
    S.write_json(Path(args.out).with_suffix(".json"), dict(vars(args), **S.env_info()))
    print(res.drop(columns=["filename", "mode", "dataset", "size"]).groupby("method").mean().round(4).to_string())
    print("saved", args.out)


if __name__ == "__main__":
    main()
