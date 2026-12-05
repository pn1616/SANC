"""Build every table, figure and in-text number of the paper from the per-image CSVs.

Inputs (all in results/10_controlled_study/, copied from SANC/results/study on Drive):
    e5_seed42.csv, e5_seed43.csv, e5_seed44.csv   diffusion arms, eta 0 and 1
    e5_classical.csv                              classical baselines and references
    final_eta1_paired.csv                         output of stats.py --ref "White noise (eta=1)"
    e0/e0_per_image.csv                           start-state diagnostic (original checkpoint)

Outputs: paper/tables/*.tex, paper/figures/*.pdf, paper/numbers.tex (\newcommand macros)

    python paper/make_tables.py
No number in the paper is typed by hand: every value comes from this script.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "10_controlled_study"
OUT = ROOT / "paper"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

SEEDS = (42, 43, 44)
METRICS = ["PSNR", "PSNR_expnorm", "SSIM", "SSIM_expnorm", "LPIPS", "SegNL_Dice", "SegNL_BF1", "mean_intensity"]
ARMS = {"White noise": "White", "SANC": "SANC", "SANC (pixel-normalised)": "SANC-norm"}

df = pd.concat([pd.read_csv(R / f"e5_seed{s}.csv") for s in SEEDS], ignore_index=True)
cl = pd.read_csv(R / "e5_classical.csv")
paired = pd.read_csv(R / "final_eta1_paired.csv")
e0 = pd.read_csv(R / "e0" / "e0_per_image.csv")

key = ["dataset", "filename"]
seed_means = df.groupby(["method", "train_seed"])[METRICS].mean()
per_img = df.groupby(["method"] + key)[METRICS].mean().reset_index()       # averaged over seeds
arm_mean = per_img.groupby("method")[METRICS].mean()
arm_sd = seed_means.groupby("method")[METRICS].std(ddof=1)
cl_mean = cl.groupby("method")[METRICS].mean()

macros = {}


def mac(name, value, fmt):
    macros[name] = format(value, fmt)


n_test = per_img[per_img.method == "White noise (eta=1)"].shape[0]
mac("Ntest", n_test, "d")
for ds, n in per_img[per_img.method == "White noise (eta=1)"].groupby("dataset").size().items():
    mac("N" + ds.replace("-", "").replace("10000", "").replace("SEG", "seg"), n, "d")


# ----------------------------------------------------------------------------- Table: main results
def cell(mean, sd=None, nd=2):
    s = f"{mean:.{nd}f}"
    return s + (f"\\,$\\pm$\\,{sd:.{nd}f}" if sd is not None and np.isfinite(sd) else "")


cols = [("PSNR", 2), ("PSNR_expnorm", 2), ("SSIM", 3), ("LPIPS", 3), ("SegNL_Dice", 3), ("SegNL_BF1", 3),
        ("mean_intensity", 3)]
lines = []
for meth, label in [("Low-light input", "Low-light input"), ("Brightness x1.8", "Gain $\\times$1.8"),
                    ("CLAHE", "CLAHE"), ("Fitted gain (train)", "Fitted gain (per dataset)")]:
    r = cl_mean.loc[meth]
    lines.append(label + " & " + " & ".join(cell(r[c], None, nd) for c, nd in cols) + r" \\")
lines.append(r"\hline")
for eta in (1, 0):
    for arm, short in ARMS.items():
        m = f"{arm} (eta={eta})"
        lines.append(f"{short}, $\\eta={eta}$ & " + " & ".join(cell(arm_mean.loc[m, c], arm_sd.loc[m, c], nd)
                                                            for c, nd in cols) + r" \\")
    lines.append(r"\hline")
ref = cl_mean.loc["Reference (well-lit)"]
lines.append(r"Well-lit reference & -- & -- & -- & -- & " + f"{ref['SegNL_Dice']:.3f} & {ref['SegNL_BF1']:.3f} & "
             f"{ref['mean_intensity']:.3f}" + r" \\")
(OUT / "tables" / "main.tex").write_text("\n".join(lines).replace("\\hline", "\\midrule") + "\n")

for meth, tag in [("Fitted gain (train)", "Gain"), ("CLAHE", "Clahe"), ("Brightness x1.8", "Bright"),
                  ("Low-light input", "Low")]:
    for c in METRICS:
        mac(f"{tag}{c.replace('_', '')}", cl_mean.loc[meth, c], ".2f" if "PSNR" in c else ".3f")
mac("RefDice", ref["SegNL_Dice"], ".3f")
mac("RefMeanInt", ref["mean_intensity"], ".3f")
for eta in (0, 1):
    for arm, short in ARMS.items():
        m = f"{arm} (eta={eta})"
        tag = short.replace("-", "") + ("EtaOne" if eta else "EtaZero")
        for c in METRICS:
            mac(f"{tag}{c.replace('_', '')}", arm_mean.loc[m, c], ".2f" if "PSNR" in c else ".3f")
            mac(f"{tag}{c.replace('_', '')}SD", arm_sd.loc[m, c], ".2f" if "PSNR" in c else ".3f")

# range of seed means of the white eta=1 arm
w1 = seed_means.loc["White noise (eta=1)"]
mac("WhiteOnePSNRexpMin", w1["PSNR_expnorm"].min(), ".2f")
mac("WhiteOnePSNRexpMax", w1["PSNR_expnorm"].max(), ".2f")
mac("WhiteOnePSNRexpRange", w1["PSNR_expnorm"].max() - w1["PSNR_expnorm"].min(), ".2f")

# diffusion vs fitted gain (image-level paired, from stats.py)
def prow(meth, metric):
    return paired[(paired.method == meth) & (paired.metric == metric)].iloc[0]


g = prow("Fitted gain (train)", "PSNR_expnorm")
mac("GainVsWhitePSNRexp", -g.mean_diff, ".2f")
g = prow("Fitted gain (train)", "SegNL_Dice")
mac("GainVsWhiteDice", -g.mean_diff, ".3f")
mac("GainVsWhiteDiceFrac", 100 * g.frac_better, ".0f")


# ----------------------------------------------------------------------------- Table: SANC vs white per seed
def per_seed_diff(arm, eta, metric):
    a = seed_means.loc[f"{arm} (eta={eta})", metric]
    w = seed_means.loc[f"White noise (eta={eta})", metric]
    return (a - w).loc[list(SEEDS)].to_numpy()


diff_metrics = [("PSNR_expnorm", "PSNR$_\\mathrm{exp}$ (dB)", 2), ("PSNR", "PSNR (dB)", 2),
                ("SSIM", "SSIM", 3), ("LPIPS", "LPIPS$\\downarrow$", 3), ("SegNL_Dice", "Dice", 3)]
lines = []
for eta in (1, 0):
    for arm in ("SANC", "SANC (pixel-normalised)"):
        short = ARMS[arm]
        for j, (c, lab, nd) in enumerate(diff_metrics):
            d = per_seed_diff(arm, eta, c)
            t = stats.ttest_1samp(d, 0.0)
            name = f"{short}, $\\eta={eta}$" if j == 0 else ""
            row = [name, lab] + [f"{x:+.{nd}f}" for x in d] + [f"{d.mean():+.{nd}f}", f"{t.pvalue:.2f}"]
            if eta == 1:
                pr = prow(f"{arm} (eta=1)", c)
                row += [f"[{pr.ci_lo:+.{nd}f}, {pr.ci_hi:+.{nd}f}]", f"{100 * pr.frac_better:.0f}\\%"]
            else:
                row += ["--", "--"]
            lines.append(" & ".join(row) + r" \\")
            tag = short.replace("-", "") + ("EtaOne" if eta else "EtaZero") + c.replace("_", "")
            for s, x in zip(SEEDS, d):
                mac(f"D{tag}Seed{dict(zip(SEEDS, 'ABC'))[s]}", x, f"+.{nd}f")
            mac(f"D{tag}Mean", d.mean(), f"+.{nd}f")
            mac(f"D{tag}P", t.pvalue, ".2f")
            if eta == 1:
                mac(f"D{tag}Lo", pr.ci_lo, f"+.{nd}f")
                mac(f"D{tag}Hi", pr.ci_hi, f"+.{nd}f")
                mac(f"D{tag}Frac", 100 * pr.frac_better, ".0f")
                mac(f"D{tag}Holm", pr.holm_p, ".1e")
        lines.append(r"\hline")
(OUT / "tables" / "sanc_vs_white.tex").write_text("\n".join(lines[:-1]).replace("\\hline", "\\midrule") + "\n")

# eta effect for white
d = (seed_means.loc["White noise (eta=1)"] - seed_means.loc["White noise (eta=0)"])
mac("EtaGainPSNRexpMin", d["PSNR_expnorm"].min(), ".2f")
mac("EtaGainPSNRexpMax", d["PSNR_expnorm"].max(), ".2f")
gaps = pd.concat([(seed_means.loc[f"{a} (eta=1)"] - seed_means.loc[f"{a} (eta=0)"])["PSNR_expnorm"] for a in ARMS])
mac("EtaGapAllMin", gaps.min(), ".1f")
mac("EtaGapAllMax", gaps.max(), ".1f")
mac("EtaGapAllMean", gaps.mean(), ".1f")

# ----------------------------------------------------------------------------- Table: per dataset (eta=1)
lines = []
for ds in ["Kvasir-SEG", "ORIGA", "HAM10000"]:
    sub = per_img[per_img.dataset == ds]
    w = sub[sub.method == "White noise (eta=1)"].set_index(key)
    row = [ds, str(len(w))]
    for arm in ("SANC", "SANC (pixel-normalised)"):
        a = sub[sub.method == f"{arm} (eta=1)"].set_index(key)
        dd = (a[METRICS] - w[METRICS])
        tag = ARMS[arm].replace("-", "") + ds.replace("-", "").replace("10000", "").replace("SEG", "seg")
        mac(f"DS{tag}PSNRexp", dd["PSNR_expnorm"].mean(), "+.2f")
        row += [f"{dd['PSNR_expnorm'].mean():+.2f}", f"{dd['SSIM'].mean():+.3f}", f"{dd['LPIPS'].mean():+.3f}",
                f"{dd['SegNL_Dice'].mean():+.3f}"]
    lines.append(" & ".join(row) + r" \\")
(OUT / "tables" / "by_dataset.tex").write_text("\n".join(lines) + "\n")

# ----------------------------------------------------------------------------- Table: E0 start state
e0m = e0.groupby("method")[["PSNR", "PSNR_expnorm", "SSIM", "LPIPS", "mean_intensity"]].mean()
order = [("Low-light input", "Low-light input"), ("Fitted gain (train)", "Fitted gain"),
         ("SANC DDIM start=zeros", "Start $x_0=\\mathbf{0}$"),
         ("SANC DDIM start=lowlight", "Start $x_0=I_\\mathrm{low}$"),
         ("SANC DDIM start=gain", "Start $x_0=$ fitted gain"),
         ("SANC DDIM start=oracle", "Start $x_0=I_\\mathrm{ref}$ (oracle)")]
lines = []
for m, lab in order:
    r = e0m.loc[m]
    lines.append(f"{lab} & {r.PSNR:.2f} & {r.PSNR_expnorm:.2f} & {r.SSIM:.3f} & {r.LPIPS:.3f} & "
                 f"{r.mean_intensity:.3f}" + r" \\")
(OUT / "tables" / "e0.tex").write_text("\n".join(lines) + "\n")
mac("EZeroRefInt", e0["ref_mean_intensity"].mean(), ".3f")
mac("EZeroN", e0[e0.method == "Low-light input"].shape[0], "d")
for m, tag in [("SANC DDIM start=zeros", "Zeros"), ("SANC DDIM start=lowlight", "Low"),
               ("SANC DDIM start=gain", "Gain"), ("SANC DDIM start=oracle", "Oracle"),
               ("Fitted gain (train)", "FitGain"), ("Low-light input", "Input")]:
    mac(f"EZero{tag}PSNR", e0m.loc[m, "PSNR"], ".2f")
    mac(f"EZero{tag}Int", e0m.loc[m, "mean_intensity"], ".3f")

# ----------------------------------------------------------------------------- Figure: per-seed differences
fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.4))
for ax, (c, lab, nd) in zip(axes, [diff_metrics[0], diff_metrics[2], diff_metrics[3], diff_metrics[4]]):
    for k, (arm, colr, off) in enumerate([("SANC", "#2a6fbb", -0.12), ("SANC (pixel-normalised)", "#d1762b", 0.12)]):
        for eta, mk in ((1, "o"), (0, "s")):
            d = per_seed_diff(arm, eta, c)
            x = np.full(3, (0 if eta == 1 else 1) + off)
            ax.scatter(x, d, marker=mk, s=22, color=colr, alpha=0.9,
                       label=f"{ARMS[arm]}" if (eta == 1 and ax is axes[0]) else None)
            ax.plot([x[0] - 0.07, x[0] + 0.07], [d.mean()] * 2, color=colr, lw=1.6)
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.set_xticks([0, 1], [r"$\eta=1$", r"$\eta=0$"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_title(lab.replace("$\\downarrow$", r" ($\downarrow$ better)").replace("PSNR$_\\mathrm{exp}$", r"PSNR$_{exp}$"),
                 fontsize=9)
    ax.tick_params(labelsize=8)
axes[0].set_ylabel("arm $-$ white noise", fontsize=9)
axes[0].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "figures" / "seed_diffs.pdf")
plt.close(fig)


# ----------------------------------------------------------------------------- Figure: noise fields
# NumPy re-implementation of study.SANCNoise (same band centres, widths and weights),
# used only for this illustration.
def sanc_np(z, M, pixel_norm=False):
    H, W = z.shape
    fy, fx = np.fft.fftfreq(H), np.fft.fftfreq(W)
    r = np.sqrt(fx[None] ** 2 + fy[:, None] ** 2)
    r = r / r.max()
    g = [np.exp(-0.5 * ((r - c) / 0.20) ** 2) for c in (0.15, 0.45, 0.80)]
    tot = sum(g) + 1e-8
    bands = [b / tot for b in g]
    Z = np.fft.fft2(z)
    comps = [np.fft.ifft2(Z * b).real for b in bands]
    w = (0.55 - 0.35 * M, 0.30 * np.ones_like(M), 0.15 + 0.35 * M)
    e = sum(wk * ck for wk, ck in zip(w, comps))
    if pixel_norm:
        C = np.array([[np.mean(bk * bl) for bl in bands] for bk in bands])
        var = sum(w[k] * w[l] * C[k, l] for k in range(3) for l in range(3))
        e = e / np.sqrt(var)
    return (e - e.mean()) / e.std()


H = 128
yy, xx = np.mgrid[:H, :H]
M = ((xx - 64) ** 2 + (yy - 64) ** 2 <= (0.2 * H * H / np.pi)).astype(float)   # 20% salient disc
rng = np.random.default_rng(0)
z = rng.standard_normal((H, H))
fields = [("White", z), ("SANC", sanc_np(z, M)), ("SANC-norm", sanc_np(z, M, True))]
# local-variance ratio salient / background over 400 draws
ratios = {}
for name, pn in (("SANC", False), ("SANC-norm", True)):
    vs, vb = [], []
    for _ in range(400):
        e = sanc_np(rng.standard_normal((H, H)), M, pn)
        vs.append(e[M > 0].var()); vb.append(e[M == 0].var())
    ratios[name] = np.mean(vs) / np.mean(vb)
mac("VarRatioSANC", ratios["SANC"], ".2f")
mac("VarRatioSANCnorm", ratios["SANC-norm"], ".2f")

fig, axes = plt.subplots(1, 4, figsize=(8.4, 2.3))
axes[0].imshow(M, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("saliency $M$", fontsize=9)
for ax, (name, f) in zip(axes[1:], fields):
    ax.imshow(f, cmap="gray", vmin=-3, vmax=3)
    ax.set_title(name + ("" if name == "White" else f" (var. ratio {ratios[name]:.2f})"), fontsize=9)
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(OUT / "figures" / "noise.pdf")
plt.close(fig)

# ----------------------------------------------------------------------------- write macros
with open(OUT / "numbers.tex", "w") as f:
    f.write("% generated by paper/make_tables.py - do not edit by hand\n")
    for k, v in sorted(macros.items()):
        name = "".join(ch for ch in k if ch.isalpha() or ch.isdigit())
        # LaTeX macro names cannot contain digits: spell them
        name = name.translate(str.maketrans("0123456789", "ABCDEFGHIJ"))
        f.write(f"\\newcommand{{\\n{name}}}{{{v}}}\n")
print(f"wrote {len(macros)} macros, tables and figures to {OUT}")
