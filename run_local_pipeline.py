"""Run the full training pipeline locally on a small slice of MELD.

This is a correctness check, not a real training run: it confirms data loading,
FFmpeg audio extraction, the forward/backward pass, checkpointing and
TensorBoard logging all work end to end on CPU.

Usage:
  python run_local_pipeline.py [--samples 24] [--epochs 2] [--batch-size 2]
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(ROOT, "dataset")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--model-dir", default=os.path.join(ROOT, "local_out"))
    args = parser.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)

    for split, sub in [("train", "train"), ("dev", "dev"), ("test", "test")]:
        if not os.path.isdir(os.path.join(DATASET, sub)):
            raise SystemExit(
                f"Missing dataset/{sub}. Run scripts/prepare_dataset.py first.")

    cmd = [
        sys.executable, os.path.join(ROOT, "training", "train.py"),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--max-samples", str(args.samples),
        "--train-dir", os.path.join(DATASET, "train"),
        "--val-dir", os.path.join(DATASET, "dev"),
        "--test-dir", os.path.join(DATASET, "test"),
        "--model-dir", args.model_dir,
    ]
    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd, cwd=os.path.join(ROOT, "training")))


if __name__ == "__main__":
    main()
