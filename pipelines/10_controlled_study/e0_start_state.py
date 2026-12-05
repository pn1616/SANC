"""E0 (Riduvarshini) - start-state diagnostic on the EXISTING checkpoint + full-test classical baselines.

Question (audit F1): is the under-exposure of SANC outputs caused by the
sampler's start state? Same checkpoint, same 25-step DDIM from t0 = 99, same
noise draw per batch; only the x0 guess inside the start state changes:

  start=lowlight  x_99 = sqrt(ab) * I_low            + sqrt(1-ab) eps_c   (current sampler)
  start=zeros     x_99 = sqrt(ab) * 0                + sqrt(1-ab) eps_c
  start=gain      x_99 = sqrt(ab) * clip(g_d * I_low) + sqrt(1-ab) eps_c   (g_d fitted on train)
  start=oracle    x_99 = sqrt(ab) * x0_ref           + sqrt(1-ab) eps_c   (diagnostic only!)

If 'oracle' reaches the reference brightness and 'lowlight' does not, F1 is
confirmed. Classical rows on all 409 test images: input, gain x1.8, fitted
gain, CLAHE. Every row also gets exposure-normalised PSNR/SSIM.

Output: per-image CSV + printed summary by method and dataset.

Usage (uses $SANC_ROOT/models/best_unet_saliency.pth and reverse_diffusion_model.pth):
    python pipelines/10_controlled_study/e0_start_state.py --out "$SANC_ROOT/results/study/e0"
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

import study as S
from sanc import config as C
from sanc.data import make_loader
from sanc.diffusion import DiffusionSchedule
from sanc.models import load_reverse_model, load_saliency_model
from sanc.utils import set_seed

STARTS = ["lowlight", "zeros", "gain", "oracle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default=None, help="default: original combined metadata (old degradation)")
    ap.add_argument("--saliency-ckpt", default=str(C.CKPT["saliency"]))
    ap.add_argument("--reverse-ckpt", default=str(C.CKPT["reverse"]))
    ap.add_argument("--T", type=int, default=C.T)
    ap.add_argument("--t0", type=int, default=C.ABLATION_T0)
    ap.add_argument("--steps", type=int, default=C.ABLATION_STEPS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="first N test images (smoke tests)")
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "study" / "e0"))
    args = ap.parse_args()
    set_seed(args.seed)
    dev, out = S.device(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.metadata:
        df = S.load_metadata(args.metadata)
    else:
        from sanc.data import build_combined_df
        df = build_combined_df()
    train, test = S.split(df, "train"), S.split(df, "test")
    if args.limit:
        test = test.groupby("dataset").head(max(1, args.limit // 3)).reset_index(drop=True)
    print(f"test images: {len(test)} {test['dataset'].value_counts().to_dict()}")

    gains = S.fit_gains(train)
    print("fitted gains (train):", {k: round(v, 3) for k, v in gains.items()})
    sal = load_saliency_model(args.saliency_ckpt, dev, return_probs=True)
    rev = load_reverse_model(args.reverse_ckpt, dev)
    sched = DiffusionSchedule(T=args.T, device=dev)
    sanc = S.make_noise_fn("sanc")          # identical to the training-time SANCNoiseColoring(1e-8)
    lp = S.Lpips(dev)

    rows = []
    for bi, b in enumerate(make_loader(test, args.batch_size)):
        low, ref = b["low_light"].to(dev), b["original"].to(dev)
        g = torch.tensor([gains[d] for d in b["dataset"]], device=dev).view(-1, 1, 1, 1)
        with torch.no_grad():
            M = sal(low)
        cands = {"Low-light input": low, "Brightness x1.8": S.gain(low, 1.8),
                 "Fitted gain (train)": S.gain(low, g), "CLAHE": S.clahe(low)}
        inits = {"lowlight": low, "zeros": None, "gain": S.gain(low, g), "oracle": ref}
        for name in STARTS:
            gen = torch.Generator(device=dev).manual_seed(args.seed * 1000 + bi)   # same draw for every start
            cands[f"SANC DDIM start={name}"] = S.sample(rev, low, M, sanc, sched, n_steps=args.steps, eta=0.0,
                                                        gen=gen, clip_x0=True, t_start=args.t0,
                                                        x0_init=inits[name])
        ref_mean = ref.mean(dim=(1, 2, 3)).cpu().numpy()
        for name, o in cands.items():
            m = S.image_metrics(o, ref, lpips_fn=lp)
            m["ref_mean_intensity"] = ref_mean
            rows += S.rows_from(m, b, method=name, seed=args.seed)
        print(f"  batch {bi + 1} done")

    res = pd.DataFrame(rows)
    path = out / "e0_per_image.csv"
    res.to_csv(path, index=False)
    cols = ["PSNR", "PSNR_expnorm", "SSIM", "SSIM_expnorm", "LPIPS", "mean_intensity", "ref_mean_intensity"]
    summ = res.groupby("method")[cols].mean().round(4)
    print("\nAll test images:\n", summ.to_string())
    print("\nPSNR by dataset:\n", res.pivot_table(index="method", columns="dataset", values="PSNR").round(3))
    print("\nMean intensity by dataset:\n",
          res.pivot_table(index="method", columns="dataset", values="mean_intensity").round(3))
    summ.to_csv(out / "e0_summary.csv")
    S.write_json(out / "e0_config.json", dict(vars(args), gains=gains, **S.env_info()))
    print("\nRead: F1 is confirmed if 'start=oracle' has mean_intensity close to ref_mean_intensity"
          " while 'start=lowlight' stays far below it.")
    print("Saved", path)


if __name__ == "__main__":
    main()
