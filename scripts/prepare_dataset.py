"""Extract MELD.Raw.tar.gz and arrange it into the layout the loaders expect.

Result:
  dataset/train/train_sent_emo.csv   dataset/train/train_splits/*.mp4
  dataset/dev/dev_sent_emo.csv       dataset/dev/dev_splits_complete/*.mp4
  dataset/test/test_sent_emo.csv     dataset/test/output_repeated_splits_test/*.mp4

Usage:
  python scripts/prepare_dataset.py [path/to/MELD.Raw.tar.gz]
"""

import os
import shutil
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(ROOT, "dataset")
WORK_DIR = os.path.join(DATASET_DIR, "_extract")

# split -> (csv name, inner archive name, expected video dir name)
SPLITS = {
    "train": ("train_sent_emo.csv", "train.tar.gz", "train_splits"),
    "dev": ("dev_sent_emo.csv", "dev.tar.gz", "dev_splits_complete"),
    "test": ("test_sent_emo.csv", "test.tar.gz", "output_repeated_splits_test"),
}


def find_file(name, root):
    for base, _, files in os.walk(root):
        if name in files:
            return os.path.join(base, name)
    return None


def find_dir(name, root):
    for base, dirs, _ in os.walk(root):
        if name in dirs:
            return os.path.join(base, name)
    return None


def extract(tar_path, dest):
    print(f"  extracting {os.path.basename(tar_path)} -> {dest}")
    with tarfile.open(tar_path) as tf:
        tf.extractall(dest)


def main():
    archive = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        DATASET_DIR, "_download", "MELD.Raw.tar.gz")
    if not os.path.exists(archive):
        raise SystemExit(f"Archive not found: {archive}")

    os.makedirs(WORK_DIR, exist_ok=True)
    print(f"Extracting outer archive: {archive}")
    extract(archive, WORK_DIR)

    for split, (csv_name, inner_tar, video_dir_name) in SPLITS.items():
        print(f"[{split}]")
        out_dir = os.path.join(DATASET_DIR, split)
        os.makedirs(out_dir, exist_ok=True)
        video_dest = os.path.join(out_dir, video_dir_name)

        if os.path.isdir(video_dest) and any(
                f.endswith(".mp4") for f in os.listdir(video_dest)):
            print(f"  {video_dir_name}/ already populated, skipping extract")
        else:
            tar_src = find_file(inner_tar, WORK_DIR)
            if not tar_src:
                raise SystemExit(f"Could not find {inner_tar} in the archive")
            extract(tar_src, out_dir)
            if not os.path.isdir(video_dest):
                found = find_dir(video_dir_name, out_dir)
                if found and found != video_dest:
                    shutil.move(found, video_dest)

        # CSV may live at the outer level or inside the split's own archive.
        csv_src = find_file(csv_name, out_dir) or find_file(csv_name, WORK_DIR)
        if not csv_src:
            raise SystemExit(f"Could not find {csv_name}")
        if os.path.abspath(csv_src) != os.path.abspath(
                os.path.join(out_dir, csv_name)):
            shutil.copy(csv_src, os.path.join(out_dir, csv_name))

        count = len([f for f in os.listdir(video_dest) if f.endswith(".mp4")])
        print(f"  {csv_name} ready, {video_dir_name}/: {count} mp4 files")

    print("\nCleaning up intermediate extract dir ...")
    shutil.rmtree(WORK_DIR, ignore_errors=True)
    print("Done.")


if __name__ == "__main__":
    main()
