"""Export our split as LOL-style folders for external repos (Retinexformer, PyDiff, GSAD).

    <out>/<split>/low/<dataset>__<stem>.png     low-light input at --size
    <out>/<split>/high/<dataset>__<stem>.png    well-lit reference at --size
    <out>/<split>/index.csv                     file name -> dataset, original filename

The images are exactly what our loader feeds SANC (same resize, same files), so
every method sees identical inputs. After running an external method on
<out>/test/low, score its outputs with score_outputs.py.

Usage:
    python pipelines/12_reviews/baselines/export_split.py --metadata $U --size 128 --out /content/lol128
"""
import os
import sys

if "--size" in sys.argv:
    os.environ["SANC_IMAGE_SIZE"] = sys.argv[sys.argv.index("--size") + 1]

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import adaptive_noise  # noqa: E402,F401  (sys.path for study)
import study as S  # noqa: E402
from sanc.data import make_loader  # noqa: E402


def key(dataset, filename):
    return f"{dataset}__{Path(str(filename)).stem}.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = S.load_metadata(args.metadata)
    for sp in args.splits:
        part = S.split(df, sp)
        root = Path(args.out) / sp
        (root / "low").mkdir(parents=True, exist_ok=True)
        (root / "high").mkdir(parents=True, exist_ok=True)
        idx = []
        for b in make_loader(part, 32):
            for k in range(len(b["filename"])):
                name = key(b["dataset"][k], b["filename"][k])
                for sub, t in (("low", b["low_light"][k]), ("high", b["original"][k])):
                    arr = (t.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                    Image.fromarray(arr).save(root / sub / name)
                idx.append(dict(file=name, dataset=b["dataset"][k], filename=b["filename"][k]))
        pd.DataFrame(idx).to_csv(root / "index.csv", index=False)
        print(sp, len(idx), "pairs ->", root)


if __name__ == "__main__":
    main()
