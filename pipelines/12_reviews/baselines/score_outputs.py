"""Score a folder of enhanced test images from ANY method with metrics_v2 (schema I2).

The folder must hold one PNG per test image named as export_split.py names
them (<dataset>__<stem>.png). Missing or wrongly sized outputs are an error,
so every method is scored on exactly the same 409 images.

Usage:
    python pipelines/12_reviews/baselines/score_outputs.py --metadata $U --segnl-ckpt $M/segnl.pth \
        --outputs /content/retinexformer_results --method "Retinexformer" --train-seed 42 --size 128 \
        --out $RR/retinexformer_s42.csv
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
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import metrics_v2 as MV  # noqa: E402
import study as S  # noqa: E402
from export_split import key  # noqa: E402
from sanc.data import make_loader  # noqa: E402
from sanc.models import load_saliency_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--segnl-ckpt", default=None)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--train-seed", type=int, default=-1)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--note", default="", help="e.g. 'budget-capped 20k iters' - stored in the ckpt column")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = S.device()
    df = S.split(S.load_metadata(args.metadata), "test")
    segnl = load_saliency_model(args.segnl_ckpt, dev, return_probs=True) if args.segnl_ckpt else None
    lp = S.Lpips(dev)
    rows, missing = [], []
    for b in make_loader(df, 32):
        outs = []
        for k in range(len(b["filename"])):
            p = Path(args.outputs) / key(b["dataset"][k], b["filename"][k])
            if not p.exists():
                missing.append(p.name); outs.append(None); continue
            im = Image.open(p).convert("RGB")
            if im.size != (args.size, args.size):
                raise SystemExit(f"{p} is {im.size}, expected {args.size}x{args.size}")
            outs.append(torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1))
        if any(o is None for o in outs):
            continue
        out = torch.stack(outs).to(dev)
        m = MV.score(out, b["original"].to(dev), b["mask"].to(dev), segnl, lp)
        rows += [dict(method=args.method, noise="-", train_seed=args.train_seed, eta=float("nan"), sample_seed=-1,
                      ckpt=args.note or "-", size=args.size, dataset=b["dataset"][k], filename=b["filename"][k],
                      **{kk: float(v[k]) for kk, v in m.items()}) for k in range(len(b["filename"]))]
    if missing:
        raise SystemExit(f"{len(missing)} outputs missing, e.g. {missing[:3]} - all test images must be scored")
    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    print(res[["PSNR", "SSIM", "MS_SSIM", "LPIPS"]].mean().round(4).to_string())
    print("saved", args.out, len(res), "images")


if __name__ == "__main__":
    main()
