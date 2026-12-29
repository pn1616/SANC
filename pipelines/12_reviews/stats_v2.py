"""Seed-level and hierarchical statistics (Meghna).  Input: per-image CSVs in schema I2
(evaluate_v2.py, baselines, or pipeline 10's evaluate.py - missing metric columns are skipped).

For every method, dataset (Kvasir-SEG, ORIGA, HAM10000) and the pooled test set:

summary.csv   mean of the per-seed test-set means, SD across training seeds, n seeds,
              95% t-interval across seeds (seeds are the replication unit); for
              single-run methods (classical, one-seed baselines) an image-bootstrap CI.

paired.csv    every diffusion method vs MATCHED white noise (same eta, size, and only the
              training seeds both have), on the paired per-image difference d[i, s]:
  * per-seed mean differences, their mean, SD, 95% t-interval and paired t-test p
    across seeds  -> PRIMARY inference (does the effect replicate across training runs?)
  * crossed random-effects interval (image x seed, balanced two-way ANOVA estimator):
        Var(mean) = (MS_seed + MS_image - MS_resid) / (I S),
    Satterthwaite degrees of freedom -> accounts for BOTH image and seed variability
  * hierarchical bootstrap: resample seeds, then images within dataset, 10,000 times
  * image-level Wilcoxon on seed-averaged differences with Holm correction - SECONDARY
    only (treats images as the only source of variance)
  * n_seeds_better: in how many seeds the method beat white noise

Usage:
    python pipelines/12_reviews/stats_v2.py results/10_controlled_study/e5_seed4*.csv --prefix out/stats
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["PSNR", "PSNR_expnorm", "SSIM", "SSIM_expnorm", "MS_SSIM", "MS_SSIM5", "LPIPS", "GMSD", "EPI",
           "SegNL_Dice", "SegNL_IoU", "SegNL_BF1", "SegNL_BIoU", "SegNL_HD95"]
LOWER_BETTER = {"LPIPS", "GMSD", "SegNL_HD95"}
DATASETS = ["Kvasir-SEG", "ORIGA", "HAM10000"]


def load(paths):
    paths = [p for p in paths if Path(p).exists()]          # unmatched shell globs are skipped
    if not paths:
        raise SystemExit("no input CSVs found")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "size" not in df:
        df["size"] = 128
    df["eta"] = df["eta"].fillna(-1)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.drop_duplicates(subset=["method", "train_seed", "size", "dataset", "filename"], keep="last")


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum() == 0:
        return out
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m)
    tmp[idx] = adj
    out[ok] = tmp
    return out


def t_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return np.nan, np.nan, np.nan
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.std(ddof=1), x.mean() - h, x.mean() + h


def crossed_ci(D):
    """D: images x seeds matrix of paired differences (balanced, no NaN)."""
    I, S_ = D.shape
    if S_ < 2 or I < 2:
        return np.nan, np.nan, np.nan
    g = D.mean()
    ms_s = I * ((D.mean(0) - g) ** 2).sum() / (S_ - 1)
    ms_i = S_ * ((D.mean(1) - g) ** 2).sum() / (I - 1)
    r = D - D.mean(1, keepdims=True) - D.mean(0, keepdims=True) + g
    ms_r = (r ** 2).sum() / ((I - 1) * (S_ - 1))
    # variance components truncated at zero (seed / image components can estimate negative)
    seed_pos, img_pos = ms_s > ms_r, ms_i > ms_r
    if seed_pos and img_pos:
        V = ms_s + ms_i - ms_r
        df = V ** 2 / (ms_s ** 2 / (S_ - 1) + ms_i ** 2 / (I - 1) + ms_r ** 2 / ((I - 1) * (S_ - 1)))
    elif seed_pos:
        V, df = ms_s, S_ - 1
    elif img_pos:
        V, df = ms_i, I - 1
    else:
        V, df = ms_r, (I - 1) * (S_ - 1)
    se = np.sqrt(V / (I * S_))
    h = stats.t.ppf(0.975, df) * se
    return g - h, g + h, df


def hier_boot(D, strata, n_boot, rng):
    I, S_ = D.shape
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    out = np.empty(n_boot)
    for b in range(n_boot):
        cols = rng.integers(0, S_, S_)
        rows = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        out[b] = D[np.ix_(rows, cols)].mean()
    return np.percentile(out, [2.5, 97.5])


def subsets(df):
    yield "Pooled", df
    for d in DATASETS:
        if (df["dataset"] == d).any():
            yield d, df[df["dataset"] == d]


def summary(df, metrics, n_boot, rng):
    rows = []
    for (method, size), g in df.groupby(["method", "size"]):
        for dname, part in subsets(g):
            r = dict(method=method, size=size, dataset=dname)
            seeds = sorted(part["train_seed"].unique())
            r["n_seeds"] = len(seeds)
            r["n_images"] = part["filename"].nunique()
            for m in metrics:
                if m not in part or part[m].isna().all():
                    continue
                per_seed = part.groupby("train_seed")[m].mean().values
                r[m] = per_seed.mean()
                if len(seeds) >= 2:
                    sd, lo, hi = t_ci(per_seed)
                    r[m + "_sd_seed"], r[m + "_lo"], r[m + "_hi"] = sd, lo, hi
                else:
                    v = part[m].dropna().values
                    bs = rng.choice(v, (n_boot, len(v))).mean(1)
                    r[m + "_lo"], r[m + "_hi"] = np.percentile(bs, [2.5, 97.5])
            rows.append(r)
    return pd.DataFrame(rows)


def white_for(method):
    if "(eta=" not in method:
        return None
    return "White noise " + method[method.index("(eta="):]


def paired(df, metrics, n_boot, rng):
    rows = []
    methods = [m for m in df["method"].unique() if white_for(m) and not m.startswith("White noise")]
    for method in sorted(methods):
        for size in sorted(df.loc[df["method"] == method, "size"].unique()):
            a = df[(df["method"] == method) & (df["size"] == size)]
            w = df[(df["method"] == white_for(method)) & (df["size"] == size)]
            seeds = sorted(set(a["train_seed"]) & set(w["train_seed"]))
            if not seeds:
                continue
            a, w = a[a["train_seed"].isin(seeds)], w[w["train_seed"].isin(seeds)]
            for m in metrics:
                if m not in a or a[m].isna().all() or w[m].isna().all():
                    continue
                pa = a.pivot_table(index=["dataset", "filename"], columns="train_seed", values=m)
                pw = w.pivot_table(index=["dataset", "filename"], columns="train_seed", values=m)
                Dall = (pa - pw).dropna()
                for dname in ["Pooled"] + DATASETS:
                    D = Dall if dname == "Pooled" else Dall[Dall.index.get_level_values(0) == dname]
                    if len(D) < 2:
                        continue
                    Dm = D.values
                    per_seed = Dm.mean(0)
                    sign = -1 if m in LOWER_BETTER else 1
                    r = dict(method=method, reference=white_for(method), size=size, dataset=dname, metric=m,
                             n_seeds=len(seeds), n_images=len(D), mean_diff=Dm.mean(),
                             per_seed_diffs=" ".join(f"{s}:{v:+.4f}" for s, v in zip(seeds, per_seed)),
                             n_seeds_better=int((sign * per_seed > 0).sum()))
                    sd, lo, hi = t_ci(per_seed)
                    r.update(seed_sd=sd, seed_lo=lo, seed_hi=hi,
                             seed_t_p=stats.ttest_1samp(per_seed, 0).pvalue if len(seeds) >= 2 else np.nan)
                    r["crossed_lo"], r["crossed_hi"], r["crossed_df"] = crossed_ci(Dm)
                    r["hboot_lo"], r["hboot_hi"] = hier_boot(Dm, np.asarray(D.index.get_level_values(0)), n_boot, rng)
                    davg = Dm.mean(1)
                    r["img_wilcoxon_p"] = stats.wilcoxon(davg).pvalue if np.any(davg != 0) else 1.0
                    r["frac_images_better"] = float((sign * davg > 0).mean())
                    rows.append(r)
    out = pd.DataFrame(rows)
    if len(out):
        out["img_wilcoxon_p_holm"] = np.nan
        for (m, dname), idx in out.groupby(["metric", "dataset"]).groups.items():
            out.loc[idx, "img_wilcoxon_p_holm"] = holm(out.loc[idx, "img_wilcoxon_p"])
        out["seed_ci_excludes_0"] = (out["seed_lo"] > 0) | (out["seed_hi"] < 0)
        out["crossed_ci_excludes_0"] = (out["crossed_lo"] > 0) | (out["crossed_hi"] < 0)
    return out


def forest(pr, metric, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = pr[pr["metric"] == metric]
    if p.empty:
        return
    labels = [f"{r.method} | {r.dataset}" + ("" if r.size == 128 else f" | {r.size}px") for r in p.itertuples()]
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(p) + 1.0))
    y = np.arange(len(p))[::-1]
    for yi, r in zip(y, p.itertuples()):
        ax.plot([r.crossed_lo, r.crossed_hi], [yi, yi], color="#222222", lw=2, solid_capstyle="round")
        for tok in r.per_seed_diffs.split():
            ax.plot(float(tok.split(":")[1]), yi, "o", ms=4, mfc="white", mec="#777777", mew=1)
        ax.plot(r.mean_diff, yi, "D", ms=5, color="#222222")
    ax.axvline(0, color="#999999", lw=1, ls="--")
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlabel(f"{metric}: method − matched white noise\n(diamond = mean, bar = 95% CI image×seed, circles = seeds)",
                  fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    df = load(args.csvs)
    metrics = [m for m in METRICS if m in df.columns]
    Path(args.prefix).parent.mkdir(parents=True, exist_ok=True)
    sm = summary(df, metrics, min(args.n_boot, 2000), rng)
    sm.to_csv(f"{args.prefix}_summary.csv", index=False)
    pr = paired(df, metrics, args.n_boot, rng)
    pr.to_csv(f"{args.prefix}_paired.csv", index=False)
    for m in ("PSNR", "SSIM", "MS_SSIM", "LPIPS", "SegNL_Dice", "SegNL_BIoU", "SegNL_HD95"):
        if len(pr) and m in set(pr["metric"]):
            forest(pr, m, f"{args.prefix}_forest_{m}.pdf")
    if len(pr):
        cols = ["method", "size", "dataset", "metric", "n_seeds", "mean_diff", "per_seed_diffs", "seed_lo", "seed_hi",
                "crossed_lo", "crossed_hi", "hboot_lo", "hboot_hi", "seed_t_p", "img_wilcoxon_p_holm"]
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(pr[pr["metric"].isin(["PSNR", "SSIM", "LPIPS", "SegNL_Dice"])][cols].round(4).to_string(index=False))
    print("wrote", f"{args.prefix}_summary.csv", f"{args.prefix}_paired.csv")


if __name__ == "__main__":
    main()
