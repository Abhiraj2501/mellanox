"""Data augmentation demo (converted from 'Data Augumentation.ipynb').

Loads images from 'Data/Sample Images', applies the two augmentation
pipelines (with and without blur/distortion) and saves side-by-side
comparison grids to artifacts/augmentation/.

    python Notebooks/data_augmentation.py              # first 10 images
    python Notebooks/data_augmentation.py --count 50
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "Data" / "Sample Images"
OUT = ROOT / "artifacts" / "augmentation"


def load_images(folder):
    images, names = [], []
    for filename in sorted(os.listdir(folder)):
        img = cv2.imread(str(Path(folder) / filename))
        if img is not None:
            images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            names.append(filename)
    return images, names


def with_blur_and_distortion():
    return A.Compose([
        A.Transpose(p=0.5),
        A.VerticalFlip(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.Rotate(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=0.25),
            A.MedianBlur(blur_limit=5, p=0.25),
            A.GaussianBlur(blur_limit=(3, 5), p=0.25),
            A.GaussNoise(std_range=(0.02, 0.08), p=0.25),
        ]),
        A.OneOf([
            A.OpticalDistortion(distort_limit=1.0, p=0.25),
            A.GridDistortion(num_steps=5, distort_limit=1.0, p=0.25),
            A.ElasticTransform(alpha=3, p=0.25),
        ]),
        A.CLAHE(clip_limit=4.0, p=0.7),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.5),
        A.Affine(translate_percent=(-0.1, 0.1), scale=(0.9, 1.1), rotate=(-15, 15), p=0.85),
        A.Resize(width=722, height=542, p=0.5),
        A.CoarseDropout(num_holes_range=(8, 8), hole_height_range=(0.05, 0.1),
                        hole_width_range=(0.05, 0.1), p=0.7),
    ])


def without_blur_and_distortion():
    return A.Compose([
        A.Transpose(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1),
        ], p=1),
        A.GaussianBlur(p=0.05),
        A.HueSaturationValue(p=0.5),
        A.RGBShift(p=0.5),
    ])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=str(DEFAULT_SRC), help="folder of input images")
    p.add_argument("--count", type=int, default=10, help="how many images to augment")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    images, names = load_images(args.src)
    print(f"Loaded {len(images)} images from {args.src}")
    if not images:
        return
    h, w, c = images[0].shape
    print(f"First image shape: height={h}, width={w}, channels={c}")
    shapes = np.array([im.shape for im in images])
    print(f"Height range {shapes[:, 0].min()}-{shapes[:, 0].max()}, "
          f"width range {shapes[:, 1].min()}-{shapes[:, 1].max()}")

    t1, t2 = with_blur_and_distortion(), without_blur_and_distortion()
    for i in range(min(args.count, len(images))):
        img = images[i]
        panels = [("Original", img),
                  ("With blur & distortion", t1(image=img)["image"]),
                  ("Without blur & distortion", t2(image=img)["image"])]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, (title, im) in zip(axes, panels):
            ax.imshow(im)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(names[i])
        path = OUT / f"augmented_{i + 1:03d}_{Path(names[i]).stem}.png"
        plt.savefig(path, dpi=90, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
