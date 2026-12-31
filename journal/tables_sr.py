"""Paper tables and graphs from the output of stats_sr.py.

    python tables_sr.py RESULTS/stats_val

Writes table_main.csv/.tex (all methods), table_sites.csv (per site) and diff_<metric>.pdf/.png
(each noise type minus white noise: mean, 95% interval and the single seeds).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics_sr import DECIMALS, LOWER_BETTER, METRICS
from stats_sr import ALL

ORDER = ["bicubic", "base", "white", "asanc", "shuffled", "global", "reversed"]
NAMES = {"bicubic": "Bicubic", "base": "Frozen model", "white": "White noise", "asanc": "A-SANC",
         "shuffled": "Shuffled A-SANC", "global": "Global spectrum", "reversed": "Reversed A-SANC"}
LABEL = {"PSNR": "PSNR (dB)", "SSIM": "SSIM", "LPIPS": "LPIPS", "SAM": "Spectral angle (deg)",
         "ERR_high": "Error above cutoff", "ERR_low": "Error below cutoff"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#d9d8d3"


def rank(method):
    return ORDER.index(method) if method in ORDER else len(ORDER)


def cell(r, m):
    d, sd = DECIMALS[m], r[m + "_seed_sd"]
    return f"{r[m]:.{d}f}" + ("" if pd.isna(sd) else f" ± {sd:.{d}f}")


def tables(s, metrics, out):
    s = s.assign(k=s["method"].map(rank)).sort_values(["k", "method", "site"])
    a = s[s["site"] == ALL]
    main = pd.DataFrame({"Method": [NAMES.get(m, m) for m in a["method"]], "Seeds": a["n_seeds"].replace(0, "-").values})
    for m in metrics:
        main[LABEL[m] + (" ↓" if m in LOWER_BETTER else " ↑")] = [cell(r, m) for _, r in a.iterrows()]
    main.to_csv(out / "table_main.csv", index=False)
    head = [c.replace("↓", "$\\downarrow$").replace("↑", "$\\uparrow$") for c in main.columns]
    body = [" & ".join(str(v).replace("±", "$\\pm$") for v in r) + " \\\\" for r in main.values]
    (out / "table_main.tex").write_text(
        "\\begin{tabular}{ll" + "r" * len(metrics) + "}\n\\hline\n" + " & ".join(head) + " \\\\\n\\hline\n"
        + "\n".join(body) + "\n\\hline\n\\end{tabular}\n", encoding="utf-8")
    p = s[s["site"] != ALL]
    site = pd.DataFrame({"Method": [NAMES.get(m, m) for m in p["method"]], "Site": p["site"].values})
    for m in metrics:
        site[LABEL[m]] = [cell(r, m) for _, r in p.iterrows()]
    site.to_csv(out / "table_sites.csv", index=False)
    print(main.to_string(index=False))


def forest(pr, m, out, demo):
    p = pr[(pr["metric"] == m) & (pr["reference"] == "white") & (pr["site"] == ALL)]
    if p.empty:
        return
    p = p.assign(k=p["method"].map(rank)).sort_values("k")
    y = np.arange(len(p))[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(p) + 1.5))
    ax.axvline(0, color=MUTED, lw=1)
    for yi, r in zip(y, p.itertuples()):
        if not np.isnan(r.crossed_lo):
            ax.plot([r.crossed_lo, r.crossed_hi], [yi, yi], color=INK, lw=2, solid_capstyle="round", zorder=2)
        seeds = [float(t.split(":")[1]) for t in r.per_seed.split()]
        ax.plot(seeds, [yi - 0.24] * len(seeds), "o", ms=4, mfc="none", mec=MUTED, mew=1, zorder=3)
        ax.plot(r.mean_diff, yi, "D", ms=7, color=INK, mec="white", mew=1.5, zorder=4)
    ax.set_yticks(y, [NAMES.get(v, v) for v in p["method"]], fontsize=9, color=INK)
    ax.set_ylim(-0.6, len(p) - 0.5)
    better = "left" if m in LOWER_BETTER else "right"
    ax.set_xlabel(f"{LABEL[m]}: difference from white noise ({better} is better)", fontsize=9, color=INK)
    ax.set_title(("MADE-UP DEMO DATA. " if demo else "") + "Diamond: mean. Bar: 95% interval. Circles: single seeds.",
                 fontsize=8, color=MUTED, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=8, colors=MUTED)
    ax.tick_params(axis="y", labelsize=9, colors=INK)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"diff_{m}.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    out = Path(ap.parse_args().folder)
    s = pd.read_csv(out / "summary.csv")
    metrics = [m for m in METRICS if m in s]
    tables(s, metrics, out)
    try:
        pr = pd.read_csv(out / "paired.csv")
    except pd.errors.EmptyDataError:
        pr = pd.DataFrame()
    if len(pr):
        for m in metrics:
            forest(pr, m, out, (out / "demo_scores").exists())
    print("\nsaved in", out)


if __name__ == "__main__":
    main()
