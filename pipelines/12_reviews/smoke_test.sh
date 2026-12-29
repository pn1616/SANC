#!/usr/bin/env bash
# CPU smoke test of every pipeline-12 script on tiny synthetic images (~5-10 min).
# Run from the repo root:  bash pipelines/12_reviews/smoke_test.sh [path/to/Zero-DCE_extension/Zero-DCE++]
set -euo pipefail
S=96                                   # >= 88 px so 4-scale MS-SSIM is defined
export SANC_IMAGE_SIZE=$S
D=${SMOKE_DIR:-/tmp/sanc_smoke12}
P10=pipelines/10_controlled_study
P=pipelines/12_reviews
ZREPO=${1:-}
rm -rf "$D"; mkdir -p "$D/src"

python $P/adaptive_noise.py
python $P/metrics_v2.py

python - "$D" <<'EOF'
import sys, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
D = Path(sys.argv[1]); rng = np.random.default_rng(0); rows = []
for ds, n_val in [("Kvasir-SEG", 3), ("ORIGA", 0), ("HAM10000", 0)]:
    for split, n in [("train", 10), ("val", n_val), ("test", 4)]:
        for i in range(n):
            yy, xx = np.mgrid[:160, :160]
            cy, cx, r = rng.integers(50, 110, 2).tolist() + [rng.integers(20, 40)]
            m = ((yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2)
            img = (np.stack([0.5 + 0.3 * m, 0.4 + 0.1 * np.sin(xx / 5), 0.3 + 0.2 * m], -1)
                   + rng.normal(0, 0.03, (160, 160, 3))).clip(0, 1)
            f = f"{ds}_{split}_{i}.png"
            Image.fromarray((img * 255).astype(np.uint8)).save(D / "src" / f)
            Image.fromarray((m * 255).astype(np.uint8)).save(D / "src" / ("mask_" + f))
            rows.append(dict(filename=f, original=str(D / "src" / f), low_light="", mask=str(D / "src" / ("mask_" + f)),
                             dataset=ds, split=split))
pd.DataFrame(rows).to_csv(D / "source.csv", index=False)
EOF

python $P10/degrade_all.py --source-metadata "$D/source.csv" --out "$D/tmp_out" --copy-to "$D/unified" --size $S
U="$D/unified/unified_metadata.csv"
python $P10/train_segmenter.py --metadata "$U" --input low_light --epochs 1 --save "$D/models/saliency.pth"
python $P10/train_segmenter.py --metadata "$U" --input original  --epochs 1 --save "$D/models/segnl.pth"
for n in white sanc asanc; do
  python $P/train_arm_v2.py --metadata "$U" --saliency-ckpt "$D/models/saliency.pth" --noise $n --seed 42 \
      --size $S --epochs 1 --max-batches 2 --out-dir "$D/models"
done
python $P/train_arm_v2.py --metadata "$U" --saliency-ckpt "$D/models/saliency.pth" --noise asanc --seed 43 \
    --size $S --epochs 1 --max-batches 2 --out-dir "$D/models"
python $P/train_arm_v2.py --metadata "$U" --saliency-ckpt "$D/models/saliency.pth" --noise white --seed 43 \
    --size $S --epochs 1 --max-batches 2 --out-dir "$D/models"
for s in 42 43; do
  extra=""; [ $s = 42 ] && extra="--classical --save-dir $D/outputs"
  python $P/evaluate_v2.py --metadata "$U" --saliency-ckpt "$D/models/saliency.pth" --segnl-ckpt "$D/models/segnl.pth" \
      --models "$D"/models/rev_*_${S}_T1000_s$s.pth --eta 1 --steps 3 --size $S $extra --out "$D/v2_s$s.csv"
done
python $P/baselines/export_split.py --metadata "$U" --size $S --splits test --out "$D/lol"
python $P/baselines/score_outputs.py --metadata "$U" --segnl-ckpt "$D/models/segnl.pth" --outputs "$D/lol/test/low" \
    --method "Identity (export check)" --size $S --out "$D/identity.csv"
if [ -n "$ZREPO" ]; then
  python $P/baselines/zero_dce_pp.py --repo "$ZREPO" --metadata "$U" --segnl-ckpt "$D/models/segnl.pth" \
      --mode train --epochs 1 --max-batches 2 --size $S --ckpt-dir "$D/models/zdce" --out "$D/zdce.csv"
  ZARGS="--zerodce-repo $ZREPO --zerodce-ckpt $D/models/zdce/zerodce_pp_${S}_s42.pth"
else
  echo "(Zero-DCE++ skipped: pass the repo path as the first argument)"; ZARGS=""
fi
python $P/real_eval/run_real.py --images "$D/unified" --max-luma 0.5 --n 6 --saliency-ckpt "$D/models/saliency.pth" \
    --models "$D/models/rev_asanc_${S}_T1000_s42.pth" --steps 3 --size $S $ZARGS --out "$D/real_unpaired.csv"
python $P/real_eval/run_real.py --low "$D/lol/test/low" --ref "$D/lol/test/high" --n 6 \
    --saliency-ckpt "$D/models/saliency.pth" --steps 3 --size $S --out "$D/real_paired.csv"
python $P/stats_v2.py "$D"/v2_s4*.csv "$D/identity.csv" --prefix "$D/stats" --n-boot 200
python $P/make_figures.py --summary "$D/stats_summary.csv" --paired "$D/stats_paired.csv" --out "$D/figs" || true
# review round: local cache, job queue with every new model type, test-time exposure matching
python $P/cache_local.py --metadata "$U" --out "$D/local"
cp "$D/models/saliency.pth" "$D/models/saliency_unified.pth"
mkdir -p "$D/reviews"
JOBS="asanc_img:42 asanc_nograd:42 asanc_noedge:42 asanc_nocomp:42 asanc_nogate:42 powerlaw:42 white:42:xaug asanc:42:xaug"
for pass in 1 2; do   # the second pass must skip everything
  U="$D/local/unified_metadata.csv" M="$D/models" MR="$D/models" RR="$D/reviews" QUEUE_EPOCHS=1 \
    QUEUE_TRAIN_EXTRA="--max-batches 2" QUEUE_EVAL_EXTRA="--steps 3" python $P/run_queue.py $JOBS
done
python $P/real_eval/run_real.py --low "$D/lol/test/low" --ref "$D/lol/test/high" --n 6 --match-exposure 0.084 \
    --saliency-ckpt "$D/models/saliency.pth" --models "$D/models/rev_white_${S}_T1000_s42_xaug.pth" --steps 3 --size $S \
    --out "$D/real_matched.csv"
echo "SMOKE TEST 12 PASSED"
