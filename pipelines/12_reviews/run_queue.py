"""Train and score a list of models one after another; safe to rerun after a disconnect.

A job is "<noise>:<seed>" or "<noise>:<seed>:xaug" (exposure-augmented training). For each job the
script trains (an unfinished model restarts from epoch 1), scores the model on the 409 test images and
writes one CSV, results/reviews/v3_<checkpoint name>.csv. Jobs that already have a CSV are skipped.

Usage: python pipelines/12_reviews/run_queue.py asanc_img:42 asanc_nogate:42 white:42:xaug
Needs the environment variables U (metadata), M (existing checkpoints), MR (new checkpoints), RR (results).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPOCHS = int(os.environ.get("QUEUE_EPOCHS", 30))
SIZE = os.environ.get("SANC_IMAGE_SIZE", "128")
TRAIN_EXTRA = os.environ.get("QUEUE_TRAIN_EXTRA", "").split()   # smoke test only
EVAL_EXTRA = os.environ.get("QUEUE_EVAL_EXTRA", "").split()     # smoke test only


def main():
    U, M, MR, RR = (os.environ[k] for k in ("U", "M", "MR", "RR"))
    sal, seg = f"{M}/saliency_unified.pth", f"{M}/segnl.pth"
    jobs, done = sys.argv[1:], []
    for k, job in enumerate(jobs, 1):
        kind, seed, *rest = job.split(":")
        if rest not in ([], ["xaug"]):
            raise SystemExit(f"bad job {job}")
        aug = bool(rest)
        tag = f"rev_{kind}_{SIZE}_T1000_s{seed}" + ("_xaug" if aug else "")
        csv = Path(RR) / f"v3_{tag}.csv"
        print(f"\n===== {k}/{len(jobs)} {tag} =====", flush=True)
        if csv.exists():
            print("already scored:", csv); done.append(csv.name); continue
        t0 = time.time()
        subprocess.run([sys.executable, str(HERE / "train_arm_v2.py"), "--metadata", U, "--saliency-ckpt", sal,
                        "--noise", kind, "--seed", seed, "--size", SIZE, "--epochs", str(EPOCHS), "--out-dir", MR]
                       + (["--exposure-aug"] if aug else []) + TRAIN_EXTRA, check=True)
        tmp = csv.with_suffix(".part.csv")
        subprocess.run([sys.executable, str(HERE / "evaluate_v2.py"), "--metadata", U, "--saliency-ckpt", sal,
                        "--segnl-ckpt", seg, "--models", f"{MR}/{tag}.pth", "--eta", "1", "--size", SIZE,
                        "--out", str(tmp)] + EVAL_EXTRA, check=True)
        tmp.rename(csv)
        done.append(csv.name)
        print(f"finished {tag} in {(time.time() - t0) / 60:.0f} min -> {csv}", flush=True)
    print("\nCSV files to send to the project thread:\n  " + "\n  ".join(done))


if __name__ == "__main__":
    main()
