"""Seed-level statistics for the super-resolution paper (adapted from pipelines/12_reviews/stats_v2.py).

    python stats_sr.py RESULTS/scores_*_val.csv --out RESULTS/stats_val
    python stats_sr.py --demo --out DEMO          # made-up scores, only to test the scripts

summary.csv   mean score of every method, per site and over all images, with the SD between training seeds
paired.csv    every noise type minus white noise, on the same images and the same seeds, and every noise
              type minus the frozen model (base) and minus bicubic. A model without seeds is reused for each seed.
    mean_diff                 mean difference (method - reference)
    seed_sd, seed_lo/hi       SD and 95% t-interval between seeds
    crossed_lo/hi             95% interval that counts image and seed variation  <- the main interval
    p_seed, p_holm            paired t-test over seeds, and Holm correction over the methods compared
    seeds_better              in how many seeds the method beat the reference
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from metrics_sr import LOWER_BETTER, METRICS

NOSEED = ("bicubic", "base")
REFERENCES = ("white", "base", "bicubic")
ALL = "All images"


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if df["split"].nunique() != 1:
        raise SystemExit(f"mixed splits: {sorted(df['split'].unique())}. Run each split separately.")
    key = ["method", "seed", "patch_id"]
    if df.duplicated(key).any():
        raise SystemExit("the same model appears twice in the input files")
    n = df.groupby(["method", "seed"])["patch_id"].agg(["size", lambda s: hash(frozenset(s))])
    if n.nunique().max() != 1:
        raise SystemExit("the models were not scored on the same images:\n" + n["size"].to_string())
    return df


def t_ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.std(ddof=1), x.mean() - h, x.mean() + h


def crossed_ci(D):
    """D: images x seeds matrix of paired differences. Two-way random-effects interval (as in stats_v2.py)."""
    I, S = D.shape
    if S < 2 or I < 2:
        return np.nan, np.nan
    g = D.mean()
    ms_s = I * ((D.mean(0) - g) ** 2).sum() / (S - 1)
    ms_i = S * ((D.mean(1) - g) ** 2).sum() / (I - 1)
    r = D - D.mean(1, keepdims=True) - D.mean(0, keepdims=True) + g
    ms_r = (r ** 2).sum() / ((I - 1) * (S - 1))
    if ms_s > ms_r and ms_i > ms_r:
        V = ms_s + ms_i - ms_r
        df = V ** 2 / (ms_s ** 2 / (S - 1) + ms_i ** 2 / (I - 1) + ms_r ** 2 / ((I - 1) * (S - 1)))
    elif ms_s > ms_r:
        V, df = ms_s, S - 1
    elif ms_i > ms_r:
        V, df = ms_i, I - 1
    else:
        V, df = ms_r, (I - 1) * (S - 1)
    h = stats.t.ppf(0.975, df) * np.sqrt(V / (I * S))
    return g - h, g + h


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    if len(order):
        out[order] = np.minimum(1, np.maximum.accumulate((len(order) - np.arange(len(order))) * p[order]))
    return out


def groups(df):
    yield ALL, df
    for s, g in df.groupby("site"):
        yield s, g


def summary(df, metrics):
    rows = []
    for method, g in df.groupby("method"):
        for site, part in groups(g):
            r = dict(method=method, site=site, n_seeds=part["seed"].nunique() if method not in NOSEED else 0,
                     n_images=part["patch_id"].nunique())
            for m in metrics:
                per_seed = part.groupby("seed")[m].mean()
                r[m] = per_seed.mean()
                r[m + "_seed_sd"] = per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def matrix(df, method, metric):
    return df[df["method"] == method].pivot(index=["site", "patch_id"], columns="seed", values=metric)


def paired(df, metrics):
    rows, have = [], set(df["method"])
    for ref in [r for r in REFERENCES if r in have]:
        for method in sorted(have - set(NOSEED) - {ref}):
            for m in metrics:
                A, B = matrix(df, method, m), matrix(df, ref, m)
                if ref in NOSEED:
                    D = A.sub(B.iloc[:, 0], axis=0)
                else:
                    seeds = sorted(set(A) & set(B))
                    if not seeds:
                        continue
                    if set(A) != set(B) and m == metrics[0]:
                        print(f"note: {method} vs {ref} uses only the shared seeds {seeds}")
                    D = A[seeds] - B[seeds]
                sign = -1 if m in LOWER_BETTER else 1
                for site in [ALL] + sorted(D.index.get_level_values(0).unique()):
                    X = D if site == ALL else D[D.index.get_level_values(0) == site]
                    ps = X.mean(axis=0)
                    sd, lo, hi = t_ci(ps)
                    clo, chi = crossed_ci(X.values)
                    rows.append(dict(
                        method=method, reference=ref, site=site, metric=m, n_seeds=len(ps), n_images=len(X),
                        mean_diff=ps.mean(), seed_sd=sd, seed_lo=lo, seed_hi=hi, crossed_lo=clo, crossed_hi=chi,
                        p_seed=stats.ttest_1samp(ps, 0).pvalue if len(ps) > 1 and sd > 0 else np.nan,
                        seeds_better=int((sign * ps > 0).sum()),
                        images_better=float((sign * X.mean(axis=1) > 0).mean()),
                        per_seed=" ".join(f"{s}:{v:+.4f}" for s, v in ps.items())))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = np.nan
        for _, i in out.groupby(["reference", "site", "metric"]).groups.items():
            out.loc[i, "p_holm"] = holm(out.loc[i, "p_seed"])
        out["interval_excludes_0"] = (out["crossed_lo"] > 0) | (out["crossed_hi"] < 0)
    return out


def pilot_check(pr):
    """The two questions for 9 January."""
    q = pr[pr["site"] == ALL].set_index(["method", "reference", "metric"])
    print("\nTrial check")
    k = ("asanc", "white", "PSNR")
    if k in q.index:
        sd = q.loc[k, "seed_sd"]
        print(f"  A-SANC minus white, PSNR: SD between seeds {sd:.3f} dB "
              f"({'OK' if sd <= 0.2 else 'too high'}, limit about 0.2)")
    found = [k for k in q.index if k[1] == "base" and k[2] == "LPIPS"]
    if not found:
        print("  LPIPS against the frozen model: base has not been scored yet")
    for k in found:
        r = q.loc[k]
        print(f"  {k[0]} minus frozen model, LPIPS: {r.mean_diff:+.4f} "
              f"[{r.crossed_lo:+.4f}, {r.crossed_hi:+.4f}] (below 0 is better)")


def demo_scores(out):
    """Made-up numbers. They only show that the scripts run."""
    rng = np.random.default_rng(0)
    img = [(s, f"{s}_demo{i}") for s in ("ESTUAMAR", "ES-LTERA", "LERIDA-1", "SUDOUE-6") for i in range(50)]
    hard = rng.normal(0, 3, len(img))
    d = out / "demo_scores"
    d.mkdir(parents=True, exist_ok=True)
    runs = [("bicubic", -1, -1.0), ("base", -1, 1.0)]
    runs += [(k, s, e) for k, e in [("white", 0), ("asanc", 0.3), ("shuffled", 0.0), ("global", 0.0), ("reversed", -0.3)]
             for s in (42, 43, 44)]
    paths = []
    for method, seed, eff in runs:
        q = hard + eff + rng.normal(0, 0.1) + rng.normal(0, 0.3, len(img))
        df = pd.DataFrame(dict(method=method, seed=seed, split="demo", site=[a for a, _ in img],
                               patch_id=[b for _, b in img], PSNR=36 + q, SSIM=0.9 + 0.005 * q,
                               LPIPS=0.2 - 0.01 * q, SAM=2 - 0.1 * q))
        paths.append(d / f"scores_{method}_{seed}_demo.csv")
        df.to_csv(paths[-1], index=False)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.demo:
        print("DEMO: these scores are made up. Never use them in the paper.")
    paths = demo_scores(out) if a.demo else a.csvs
    if not paths:
        raise SystemExit("give the score CSV files, or --demo")
    df = load(paths)
    metrics = [m for m in METRICS if m in df and df[m].notna().all()]
    skipped = [m for m in METRICS if m in df and m not in metrics]
    if skipped:
        print("left out, because some models have no value:", skipped)
    s = summary(df, metrics)
    s.to_csv(out / "summary.csv", index=False)
    print(s[s["site"] == ALL][["method", "n_seeds", "n_images"] + metrics].round(4).to_string(index=False))
    pr = paired(df, metrics)
    pr.to_csv(out / "paired.csv", index=False)
    if len(pr):
        show = pr[(pr["site"] == ALL) & (pr["reference"] == "white")]
        if len(show):
            print("\nDifference from white noise, all images")
            print(show[["method", "metric", "n_seeds", "mean_diff", "seed_sd", "crossed_lo", "crossed_hi",
                        "seeds_better", "p_holm"]].round(4).to_string(index=False))
        pilot_check(pr)
    print("\nsaved", out / "summary.csv", "and", out / "paired.csv")


if __name__ == "__main__":
    main()
