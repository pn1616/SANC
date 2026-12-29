"""Figure: A-SANC cue maps and band weights for one test image per dataset (Madhav).

Rows = datasets; columns = low-light input (shown x3 brighter), saliency M, gradient G,
edge density E, complexity S, confidence c, high-band weight w_H (A-SANC) and w_H of
original SANC. No model training needed (only the saliency checkpoint).

Usage:
    python pipelines/12_reviews/cue_maps.py --metadata $U --saliency-ckpt $M/saliency_unified.pth --out cue_maps.pdf
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptive_noise as A  # noqa: E402
import study as S  # noqa: E402
from sanc.data import make_loader  # noqa: E402
from sanc.models import load_saliency_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--saliency-ckpt", required=True)
    ap.add_argument("--index", type=int, default=0, help="which test image of each dataset")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = S.device()
    test = S.split(S.load_metadata(args.metadata), "test")
    pick = test.groupby("dataset").nth(args.index).reset_index(drop=True)
    b = next(iter(make_loader(pick, len(pick))))
    low = b["low_light"].to(dev)
    sal = load_saliency_model(args.saliency_ckpt, dev, return_probs=True)
    with torch.no_grad():
        M = sal(low)
        w, cue = A.AdaptiveSANCNoise().weights(M, low)
    wsanc = 0.15 + 0.35 * M.clamp(0, 1)
    cols = [("Low-light (x3)", None), ("M", cue["M"]), ("G", cue["G"]), ("E", cue["E"]), ("S", cue["S"]),
            ("c = |2M-1|", cue["c"]), ("A-SANC $w_H$", w[2]), ("SANC $w_H$", wsanc)]
    fig, axes = plt.subplots(len(pick), len(cols), figsize=(1.35 * len(cols), 1.45 * len(pick)))
    for i in range(len(pick)):
        for j, (name, t) in enumerate(cols):
            ax = axes[i, j]
            if t is None:
                ax.imshow((low[i] * 3).clamp(0, 1).permute(1, 2, 0).cpu().numpy())
            else:
                vmax = 0.6 if "w_H" in name else 1.0
                ax.imshow(t[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=vmax)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(name, fontsize=7)
            if j == 0:
                ax.set_ylabel(b["dataset"][i], fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(args.out, dpi=200)
    print("saved", args.out, "| images:", list(b["filename"]))


if __name__ == "__main__":
    main()
