"""Zero-DCE++ baseline (Riduvarshini).

Li, Guo, Loy, "Learning to Enhance Low-Light Image via Zero-Reference Deep
Curve Estimation", IEEE TPAMI 2021.  Official code:
https://github.com/Li-Chongyi/Zero-DCE_extension  (clone it; pass --repo .../Zero-DCE++)

The network (model.enhance_net_nopool) and the four losses (Myloss.L_color,
L_spa, L_exp, L_TV) are imported UNCHANGED from the official repository. The
training loop copies lowlight_train.py: Adam lr 1e-4, weight decay 1e-4,
gradient clip 0.1, batch 8, E = 0.6, loss = 1600 L_TV + L_spa + 5 L_col + 10 L_exp,
scale_factor 1, 100 epochs. Only the data differ: our unified training split's
LOW-LIGHT images (zero-reference: the references are never used), at our image
size (128/256) instead of the repo's 512.

Modes:
  --mode train       train on our data (main comparison row "Zero-DCE++")
  --mode pretrained  official Epoch99.pth snapshot, zero-shot (secondary row,
                     "Zero-DCE++ (pretrained, zero-shot)")
Then enhance the test split and score with metrics_v2 (schema I2).

Usage:
    git clone https://github.com/Li-Chongyi/Zero-DCE_extension /content/zdce
    python pipelines/12_reviews/baselines/zero_dce_pp.py --repo /content/zdce/Zero-DCE++ \
        --metadata $U --segnl-ckpt $M/segnl.pth --mode train --seed 42 --size 128 \
        --ckpt-dir $MR/zerodce --out $RR/zerodce_train_s42.csv
"""
import os
import sys

if "--size" in sys.argv:
    os.environ["SANC_IMAGE_SIZE"] = sys.argv[sys.argv.index("--size") + 1]

import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))            # pipelines/12_reviews
import metrics_v2 as MV  # noqa: E402
import study as S  # noqa: E402
from sanc import config as C  # noqa: E402
from sanc.data import make_loader  # noqa: E402
from sanc.models import load_saliency_model  # noqa: E402
from sanc.utils import set_seed  # noqa: E402


def import_official(repo):
    if not torch.cuda.is_available():         # the official losses call .cuda(); CPU smoke tests only
        torch.Tensor.cuda = lambda self, *a, **k: self
    sys.path.insert(0, str(repo))
    import model as zmodel  # noqa: E402
    import Myloss  # noqa: E402
    return zmodel, Myloss


def train(args, zmodel, Myloss, dev, df):
    net = zmodel.enhance_net_nopool(1).to(dev)
    ck = Path(args.ckpt_dir) / f"zerodce_pp_{args.size}_s{args.seed}.pth"
    ck.parent.mkdir(parents=True, exist_ok=True)
    start = 0
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-4)
    if ck.exists():
        state = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); start = state["epoch"] + 1
        print("resuming from epoch", state["epoch"])
    L_color, L_spa, L_exp, L_TV = Myloss.L_color(), Myloss.L_spa(), Myloss.L_exp(16), Myloss.L_TV()
    loader = make_loader(S.split(df, "train"), 8, shuffle=True)
    net.train()
    for ep in range(start, args.epochs):
        t0, tot, n = time.time(), 0.0, 0
        for bi, b in enumerate(loader):
            if args.max_batches and bi >= args.max_batches:
                break
            x = b["low_light"].to(dev)
            enh, Amap = net(x)
            loss = (1600 * L_TV(Amap) + torch.mean(L_spa(enh, x)) + 5 * torch.mean(L_color(enh))
                    + 10 * torch.mean(L_exp(enh, 0.6)))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)
            opt.step()
            tot, n = tot + loss.item(), n + 1
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "epoch": ep}, ck)
        print(f"epoch {ep + 1}/{args.epochs} loss {tot / max(n, 1):.4f} {time.time() - t0:.0f}s", flush=True)
    net.eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help=".../Zero-DCE_extension/Zero-DCE++")
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--segnl-ckpt", default=None)
    ap.add_argument("--mode", choices=["train", "pretrained"], default="train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--ckpt-dir", default="zerodce_ckpt")
    ap.add_argument("--max-batches", type=int, default=None, help="smoke tests only")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert C.IMAGE_SIZE == args.size
    set_seed(args.seed)
    dev = S.device()
    zmodel, Myloss = import_official(args.repo)
    df = S.load_metadata(args.metadata)
    if args.mode == "train":
        net, name, tseed = train(args, zmodel, Myloss, dev, df), "Zero-DCE++", args.seed
    else:
        net = zmodel.enhance_net_nopool(1).to(dev)
        net.load_state_dict(torch.load(Path(args.repo) / "snapshots_Zero_DCE++" / "Epoch99.pth", map_location=dev))
        net.eval()
        name, tseed = "Zero-DCE++ (pretrained, zero-shot)", -1
    test = S.split(df, "test")
    if args.limit:
        test = test.groupby("dataset").head(max(1, args.limit // 3)).reset_index(drop=True)
    segnl = load_saliency_model(args.segnl_ckpt, dev, return_probs=True) if args.segnl_ckpt else None
    lp = S.Lpips(dev)
    rows = []
    with torch.no_grad():
        for b in make_loader(test, 32):
            low, ref, mask = b["low_light"].to(dev), b["original"].to(dev), b["mask"].to(dev)
            out, _ = net(low)
            m = MV.score(out.clamp(0, 1), ref, mask, segnl, lp)
            n = len(b["filename"])
            rows += [dict(method=name, noise="-", train_seed=tseed, eta=float("nan"), sample_seed=-1,
                          ckpt=args.mode, size=args.size, dataset=b["dataset"][k], filename=b["filename"][k],
                          **{kk: float(v[k]) for kk, v in m.items()}) for k in range(n)]
    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    S.write_json(Path(args.out).with_suffix(".json"), dict(vars(args), **S.env_info()))
    print(res[["PSNR", "SSIM", "MS_SSIM", "LPIPS"]].mean().round(4).to_string())
    print("saved", args.out)


if __name__ == "__main__":
    main()
