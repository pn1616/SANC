"""E2 / E3 (Madhav) - train a U-Net segmenter on the unified data.

  --input low_light  -> the saliency network M used by SANC (Experiment A recipe:
                        BCE + Dice, Adam 1e-4, 20 epochs, best validation Dice)
  --input original   -> SegNL, the FIXED structure evaluator trained on well-lit
                        references (audit F4). It must NOT be the saliency model.

Validation now uses all three datasets (degrade_all.py carved ORIGA/HAM val).
After training it reports test Dice per dataset on BOTH references and
low-light inputs; SegNL should score high on references.

Usage:
    python pipelines/10_controlled_study/train_segmenter.py --metadata $U/unified_metadata.csv \
        --input low_light --save "$SANC_ROOT/models/study/saliency_unified.pth"
    python pipelines/10_controlled_study/train_segmenter.py --metadata $U/unified_metadata.csv \
        --input original  --save "$SANC_ROOT/models/study/segnl.pth"
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

import study as S
from sanc import config as C
from sanc.data import make_loader
from sanc.losses import BCEDiceLoss
from sanc.metrics import per_image_dice_iou
from sanc.models import UNet
from sanc.utils import set_seed


@torch.no_grad()
def evaluate(model, loader, key, dev):
    model.eval()
    rows = []
    for b in loader:
        probs = torch.sigmoid(model(b[key].to(dev)))
        d, j = per_image_dice_iou(probs, b["mask"].to(dev))
        rows += [dict(dataset=ds, dice=float(dd), iou=float(jj)) for ds, dd, jj in zip(b["dataset"], d, j)]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--input", choices=["low_light", "original"], required=True)
    ap.add_argument("--save", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--max-batches", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()
    set_seed(args.seed)
    dev = S.device()
    df = S.load_metadata(args.metadata)
    tr, va, te = (S.split(df, s) for s in ("train", "val", "test"))
    print(f"train {len(tr)} | val {len(va)} | test {len(te)} | input={args.input} | device {dev}")

    model = UNet(3, 1, return_probs=False).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = BCEDiceLoss().to(dev)
    tl, vl = make_loader(tr, args.batch_size, shuffle=True), make_loader(va, args.batch_size)
    best, hist = -1.0, []
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for bi, b in enumerate(tl):
            if args.max_batches and bi >= args.max_batches:
                break
            x, y = b[args.input].to(dev), b["mask"].to(dev)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            run, n = run + loss.item(), n + 1
        v = evaluate(model, vl, args.input, dev)
        vd = v["dice"].mean()
        per = v.groupby("dataset")["dice"].mean().round(4).to_dict()
        is_best = vd > best
        if is_best:
            best = vd
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_dice": vd,
                        "input": args.input, "metadata": args.metadata}, args.save)
        hist.append(dict(epoch=ep, train_loss=run / max(n, 1), val_dice=vd, **{f"val_{k}": x for k, x in per.items()},
                         seconds=time.time() - t0, best=is_best))
        print(f"epoch {ep:02d} | loss {run / max(n, 1):.4f} | val Dice {vd:.4f} {per} | "
              f"{time.time() - t0:.0f}s" + (" | BEST" if is_best else ""))

    pd.DataFrame(hist).to_csv(Path(args.save).with_suffix(".history.csv"), index=False)
    model.load_state_dict(torch.load(args.save, map_location=dev, weights_only=False)["model_state_dict"])
    tel = make_loader(te, args.batch_size)
    res = []
    for key in ("original", "low_light"):
        r = evaluate(model, tel, key, dev).groupby("dataset")[["dice", "iou"]].mean()
        r["scored_on"] = key
        res.append(r.reset_index())
    res = pd.concat(res)
    res.to_csv(Path(args.save).with_suffix(".test.csv"), index=False)
    S.write_json(Path(args.save).with_suffix(".json"), dict(vars(args), best_val_dice=best, **S.env_info()))
    print("\nTest Dice / IoU (per dataset):\n", res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
