"""LaTeX tables and figures for the revised paper, from stats_v2.py outputs only (Meghna).

Writes into --out:
  rev_main.tex        pooled test set, every method: mean (SD across seeds) per metric
  rev_by_dataset.tex  the same per dataset for the diffusion arms and the best baselines
  rev_paired.tex      every method vs matched white noise: mean difference, per-seed signs,
                      seed-level 95% CI and crossed (image x seed) 95% CI, per dataset
  resolution.pdf      metric vs image size for methods run at 128 and 256 (if any)
No number is typed by hand: re-run this script after every new CSV.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MAIN = [("PSNR", "PSNR", 2), ("SSIM", "SSIM", 3), ("MS_SSIM", "MS-SSIM", 3), ("LPIPS", "LPIPS$\\downarrow$", 3),
        ("GMSD", "GMSD$\\downarrow$", 3), ("SegNL_Dice", "Dice", 3), ("SegNL_BIoU", "B-IoU", 3),
        ("SegNL_HD95", "HD95$\\downarrow$", 1)]
PAIRED = [("PSNR", 2), ("SSIM", 3), ("MS_SSIM", 3), ("LPIPS", 3), ("SegNL_Dice", 3), ("SegNL_BIoU", 3),
          ("SegNL_HD95", 1)]


def esc(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def cell(r, m, d):
    if m not in r or pd.isna(r[m]):
        return "--"
    s = f"{r[m]:.{d}f}"
    sd = r.get(m + "_sd_seed")
    return s + (f"\\,$\\pm$\\,{sd:.{d}f}" if sd is not None and not pd.isna(sd) else "")


def table(sm, path, caption, label, cols):
    cols = [c for c in cols if c[0] in sm.columns]
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}\\label{{{label}}}", "\\scriptsize",
             "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{l" + "c" * (len(cols) + 1) + "}", "\\toprule",
             "Method & $n_s$ & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for _, r in sm.iterrows():
        lines.append(f"{esc(r['method'])} & {int(r['n_seeds'])} & " + " & ".join(cell(r, m, d) for m, _, d in cols)
                     + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n")


def paired_table(pr, path):
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Each method minus matched white noise (same $\\eta$, size and training seeds). "
             "Signs: per-seed differences (+ = better). Seed CI: 95\\% $t$-interval across seeds. "
             "Crossed CI: 95\\% interval from the image$\\times$seed random-effects model.}\\label{tab:rev_paired}",
             "\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{lllrlcc}", "\\toprule",
             "Method & Data & Metric & $\\Delta$ & Signs & Seed CI & Crossed CI \\\\", "\\midrule"]
    lower = {"LPIPS", "GMSD", "SegNL_HD95"}
    for (meth, size), g in pr.groupby(["method", "size"], sort=False):
        for m, d in PAIRED:
            for _, r in g[g["metric"] == m].iterrows():
                signs = "".join("+" if ((-1 if m in lower else 1) * float(t.split(":")[1])) > 0 else "$-$"
                                for t in str(r["per_seed_diffs"]).split())
                ci = lambda lo, hi: "--" if pd.isna(lo) else f"[{lo:+.{d}f}, {hi:+.{d}f}]"  # noqa: E731
                name = esc(meth) + ("" if size == 128 else f" ({size})")
                lines.append(f"{name} & {esc(r['dataset'])} & {esc(m)} & {r['mean_diff']:+.{d}f} & {signs} & "
                             f"{ci(r['seed_lo'], r['seed_hi'])} & {ci(r['crossed_lo'], r['crossed_hi'])} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n")


def resolution_fig(sm, path):
    both = sm[sm["dataset"] == "Pooled"].groupby("method")["size"].nunique()
    meths = both[both > 1].index.tolist()
    if not meths:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [m for m in ("PSNR", "MS_SSIM", "SegNL_BIoU", "SegNL_HD95") if m in sm]
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.4 * len(metrics), 2.4))
    marks = ["o", "s", "D", "^", "v"]
    for ax, m in zip(np.atleast_1d(axes), metrics):
        for k, meth in enumerate(meths):
            p = sm[(sm["method"] == meth) & (sm["dataset"] == "Pooled")].sort_values("size")
            lo, hi = p.get(m + "_lo"), p.get(m + "_hi")
            err = None if lo is None else [p[m] - lo, hi - p[m]]
            ax.errorbar(p["size"], p[m], yerr=err, marker=marks[k % 5], color="#333333", ms=4, lw=1, capsize=2,
                        label=meth, mfc="white" if k % 2 else "#333333")
        ax.set_xticks(sorted(sm["size"].unique()))
        ax.set_title(m.replace("SegNL_", ""), fontsize=8)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    np.atleast_1d(axes)[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--paired", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sm = pd.read_csv(args.summary)
    sm = sm[sm["method"] != "Reference (well-lit)"]
    pooled = sm[sm["dataset"] == "Pooled"].sort_values(["size", "method"])
    table(pooled, out / "rev_main.tex", "Pooled test set ($n=409$). Mean $\\pm$ SD across training seeds; "
          "$n_s$ = number of training seeds.", "tab:rev_main", MAIN)
    diff = sm[(sm["dataset"] != "Pooled") & sm["method"].str.contains("eta=1|Zero-DCE|MSRCR|Fitted", regex=True)]
    table(diff.assign(method=diff["method"] + " / " + diff["dataset"]).sort_values(["size", "dataset", "method"]),
          out / "rev_by_dataset.tex", "Per-dataset results (mean $\\pm$ SD across seeds).", "tab:rev_by_dataset",
          MAIN)
    pr = pd.read_csv(args.paired)
    if len(pr):
        paired_table(pr, out / "rev_paired.tex")
    made = resolution_fig(sm, out / "resolution.pdf")
    print("wrote tables to", out, "| resolution figure:", made)


if __name__ == "__main__":
    main()
