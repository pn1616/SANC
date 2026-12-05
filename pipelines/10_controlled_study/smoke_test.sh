#!/usr/bin/env bash
# CPU smoke test of every pipeline-10 script on tiny synthetic images (~3-5 min).
# Run from the repo root:  bash pipelines/10_controlled_study/smoke_test.sh
set -euo pipefail
export SANC_IMAGE_SIZE=32
D=${SMOKE_DIR:-/tmp/sanc_smoke}
P=pipelines/10_controlled_study
rm -rf "$D"; mkdir -p "$D/src"

python - "$D" <<'EOF'
import sys, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
D = Path(sys.argv[1]); rng = np.random.default_rng(0); rows = []
for ds, n_val in [("Kvasir-SEG", 3), ("ORIGA", 0), ("HAM10000", 0)]:
    for split, n in [("train", 10), ("val", n_val), ("test", 4)]:
        for i in range(n):
            yy, xx = np.mgrid[:48, :48]
            cy, cx, r = rng.integers(14, 34, 2).tolist() + [rng.integers(6, 12)]
            m = ((yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2)
            img = (np.stack([0.5 + 0.3 * m, 0.4 + 0.1 * np.sin(xx / 3), 0.3 + 0.2 * m], -1)
                   + rng.normal(0, 0.03, (48, 48, 3))).clip(0, 1)
            f = f"{ds}_{split}_{i}.png"
            Image.fromarray((img * 255).astype(np.uint8)).save(D / "src" / f)
            Image.fromarray((m * 255).astype(np.uint8)).save(D / "src" / ("mask_" + f))
            rows.append(dict(filename=f, original=str(D / "src" / f), low_light="", mask=str(D / "src" / ("mask_" + f)),
                             dataset=ds, split=split))
pd.DataFrame(rows).to_csv(D / "source.csv", index=False)
EOF

python $P/degrade_all.py --source-metadata "$D/source.csv" --out "$D/tmp_out" --copy-to "$D/unified"
U="$D/unified/unified_metadata.csv"
python $P/train_segmenter.py --metadata "$U" --input low_light --epochs 2 --save "$D/models/saliency.pth"
python $P/train_segmenter.py --metadata "$U" --input original  --epochs 2 --save "$D/models/segnl.pth"
for n in white sanc sanc_norm blue; do
  python $P/train_arm.py --metadata "$U" --saliency-ckpt "$D/models/saliency.pth" --noise $n --seed 42 \
      --epochs 2 --T 1000 --out-dir "$D/models"
done
# resume check: asking for 3 epochs continues from epoch 2
python $P/train_arm.py --metadata "$U" --saliency-ckpt "$D/models/saliency.pth" --noise white --seed 42 \
    --epochs 3 --T 1000 --out-dir "$D/models"
python $P/train_arm.py --metadata "$U" --saliency-ckpt "$D/models/saliency.pth" --noise sanc --seed 43 \
    --epochs 1 --T 100 --tag old_style_T100 --out-dir "$D/models"
python $P/e0_start_state.py --metadata "$U" --saliency-ckpt "$D/models/saliency.pth" \
    --reverse-ckpt "$D/models/old_style_T100.pth" --T 100 --steps 5 --out "$D/e0"
python $P/evaluate.py --metadata "$U" --saliency-ckpt "$D/models/saliency.pth" --segnl-ckpt "$D/models/segnl.pth" \
    --models "$D"/models/rev_*_T1000_s42.pth --eta 0 1 --steps 5 --classical --out "$D/e5_s42.csv"
python $P/stats.py "$D/e5_s42.csv" --ref "White noise (eta=0)" --prefix "$D/final" --n-boot 200
echo "SMOKE TEST PASSED"
