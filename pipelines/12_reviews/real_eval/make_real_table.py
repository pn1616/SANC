"""tables/rev_real.tex from run_real.py CSVs (paired and unpaired kept in separate blocks).

    python pipelines/12_reviews/real_eval/make_real_table.py --paired real_paired_endo4ie.csv \
        --unpaired real_unpaired_capsule.csv --out paper/latex_rev/tables/rev_real.tex
"""
import argparse

import pandas as pd

PAIRED = [("PSNR", 2), ("SSIM", 3), ("MS_SSIM", 3), ("LPIPS", 3), ("GMSD", 3)]
UNPAIRED = [("mean_luma", 3), ("entropy", 2), ("LOE", 1), ("EPI_input", 3), ("noise_amp", 2)]
HEAD = {"MS_SSIM": "MS-SSIM", "LPIPS": "LPIPS$\\downarrow$", "GMSD": "GMSD$\\downarrow$", "mean_luma": "luma",
        "LOE": "LOE$\\downarrow$", "EPI_input": "EPI$_\\mathrm{in}$", "noise_amp": "noise amp.$\\downarrow$"}


def block(df, cols, title):
    cols = [(c, d) for c, d in cols if c in df and not df[c].isna().all()]
    g = df.groupby("method")[[c for c, _ in cols]].mean()
    n = df["filename"].nunique()
    lines = [f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{{title}, $n={n}$}}}} \\\\",
             "Method & " + " & ".join(HEAD.get(c, c) for c, _ in cols) + " \\\\", "\\midrule"]
    for m, r in g.iterrows():
        lines.append(m.replace("_", "\\_") + " & " + " & ".join(f"{r[c]:.{d}f}" for c, d in cols) + " \\\\")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", default=None)
    ap.add_argument("--unpaired", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    body = []
    if a.paired:
        body += block(pd.read_csv(a.paired), PAIRED, "Paired (Endo4IE, generated dark images)") + ["\\midrule"]
    if a.unpaired:
        body += block(pd.read_csv(a.unpaired), UNPAIRED, "Unpaired real frames (no reference)")
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Real low-light endoscopy images (zero-shot; models trained on synthetic degradations). "
             "Paired and unpaired results are separate and not comparable with Table~\\ref{tab:rev_main}.}"
             "\\label{tab:rev_real}", "\\scriptsize", "\\begin{tabular}{l" + "r" * 5 + "}", "\\toprule"]
    lines += body + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
