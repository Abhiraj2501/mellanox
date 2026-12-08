"""Download skin-lesion images for local training.

The original project trained on the full-resolution Kaggle/ISIC dataset
(~60 GB) on Azure. This script instead pulls the public 256px thumbnails
from the ISIC Archive (no login required) for the image IDs listed in
`Data/Processed CSV's/train_2020_and_2019_with_9_Labels.csv`, so the whole
pipeline runs on a laptop.

    python download_images.py                      # 400 images per class
    python download_images.py --per-class 1000     # bigger, slower, better
    python download_images.py --per-class 0        # everything (~58k, ~550 MB)
"""
import argparse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

import utils

THUMB_URL = "https://isic-archive.s3.us-east-1.amazonaws.com/thumbnails/{}_thumbnail.jpg"


def fetch(image_id, out_dir):
    dest = out_dir / f"{image_id}.jpg"
    if dest.exists() and dest.stat().st_size > 0:
        return image_id, True
    try:
        with urllib.request.urlopen(THUMB_URL.format(image_id), timeout=30) as r:
            data = r.read()
        dest.write_bytes(data)
        return image_id, True
    except Exception:
        return image_id, False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-class", type=int, default=400,
                   help="max images per diagnosis class (0 = all)")
    p.add_argument("--test-images", type=int, default=50,
                   help="number of unlabeled 2020 test-set images to fetch for prediction")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    utils.fix_ssl_certificates()
    train_dir = utils.IMAGE_DIR / "train"
    test_dir = utils.IMAGE_DIR / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(utils.PROCESSED_CSV_DIR / "train_2020_and_2019_with_9_Labels.csv")
    if args.per_class > 0:
        labels = (labels.sample(frac=1, random_state=args.seed)
                  .groupby("diagnosis").head(args.per_class).reset_index(drop=True))
    print("Images to download per class:\n", labels["diagnosis"].value_counts().to_string())

    test = pd.read_csv(utils.PROCESSED_CSV_DIR / "test_2020_no_PateintDetail.csv")
    test = test.sample(min(len(test), args.test_images), random_state=args.seed)

    jobs = [(i, train_dir) for i in labels["image"]] + [(i, test_dir) for i in test["image"]]
    ok = set()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fetch, i, d) for i, d in jobs]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
            image_id, success = f.result()
            if success:
                ok.add(image_id)

    labels = labels[labels["image"].isin(ok)].reset_index(drop=True)
    test = test[test["image"].isin(ok)].reset_index(drop=True)
    labels.to_csv(utils.IMAGE_DIR / "train_labels.csv", index=False)
    test.to_csv(utils.IMAGE_DIR / "test_images.csv", index=False)
    print(f"\nDone: {len(labels)} labeled training images in {train_dir}")
    print(f"      {len(test)} unlabeled test images in {test_dir}")
    print(f"Label file: {utils.IMAGE_DIR / 'train_labels.csv'}")


if __name__ == "__main__":
    main()
