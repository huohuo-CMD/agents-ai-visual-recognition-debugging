#!/usr/bin/env python3
"""
Prepare FireNET dataset for training.

Usage:
    python scripts/prepare_firenet.py --zip FireNET-master.zip --out data/
"""
import os
import sys
import argparse
import shutil
import zipfile
import random
from pathlib import Path
from collections import Counter

random.seed(42)


def extract_firenet(zip_path: str, extract_to: str):
    """Extract FireNET zip archive."""
    print(f"[1/4] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_to)
    print(f"      Extracted to {extract_to}")


def find_images(directory: str, extensions=(".jpg", ".jpeg", ".png", ".bmp", ".webp")):
    """Recursively find image files."""
    imgs = []
    for ext in extensions:
        imgs.extend(Path(directory).rglob(f"*{ext}"))
        imgs.extend(Path(directory).rglob(f"*{ext.upper()}"))
    return sorted(set(str(p) for p in imgs))


def split_and_copy(images: list, train_dir: str, val_dir: str, val_ratio=0.2, prefix="img"):
    """Shuffle and split images into train/val directories."""
    random.shuffle(images)
    split_idx = int(len(images) * (1 - val_ratio))
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    for i, src in enumerate(train_imgs):
        ext = Path(src).suffix
        dst = os.path.join(train_dir, f"{prefix}_train_{i:04d}{ext}")
        shutil.copy2(src, dst)

    for i, src in enumerate(val_imgs):
        ext = Path(src).suffix
        dst = os.path.join(val_dir, f"{prefix}_val_{i:04d}{ext}")
        shutil.copy2(src, dst)

    return len(train_imgs), len(val_imgs)


def main():
    parser = argparse.ArgumentParser(description="Prepare FireNET dataset")
    parser.add_argument("--zip", default="FireNET-master.zip", help="Path to FireNET zip")
    parser.add_argument("--out", default="data", help="Output data directory")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--cleanup", action="store_true", help="Remove extracted raw files after copy")
    args = parser.parse_args()

    base = Path(args.out)
    raw_dir = base / "raw" / "firenet_extracted"

    if not os.path.exists(args.zip):
        print(f"ERROR: Zip file not found: {args.zip}")
        print("Please download FireNET dataset from:")
        print("  https://github.com/OlafenwaMoses/FireNET")
        sys.exit(1)

    # Extract
    extract_firenet(args.zip, str(raw_dir))

    # Locate extracted content
    fire_dirs = []
    non_fire_dirs = []
    for root, dirs, files in os.walk(raw_dir):
        root_name = Path(root).name.lower()
        if "fire" in root_name and "non" not in root_name:
            fire_dirs.append(root)
        elif "non" in root_name and "fire" in root_name:
            non_fire_dirs.append(root)

    # Fallback: if no directories matched by name, try common structure
    if not fire_dirs:
        candidate = raw_dir / "fire_dataset" / "fire_images"
        if candidate.exists():
            fire_dirs = [str(candidate)]
    if not non_fire_dirs:
        candidate = raw_dir / "fire_dataset" / "non_fire_images"
        if candidate.exists():
            non_fire_dirs = [str(candidate)]

    # Collect images
    print("[2/4] Scanning images ...")
    fire_images = []
    for d in fire_dirs:
        fire_images.extend(find_images(d))
    non_fire_images = []
    for d in non_fire_dirs:
        non_fire_images.extend(find_images(d))

    print(f"      Found {len(fire_images)} fire images")
    print(f"      Found {len(non_fire_images)} non-fire images")

    if len(fire_images) == 0 and len(non_fire_images) == 0:
        print("ERROR: No images found. Check the zip content structure.")
        sys.exit(1)

    # Copy and split
    print("[3/4] Splitting into train/val ...")
    ft, fv = split_and_copy(fire_images, str(base / "train" / "fire"), str(base / "val" / "fire"),
                            val_ratio=args.val_ratio, prefix="fire")
    nt, nv = split_and_copy(non_fire_images, str(base / "train" / "non_fire"), str(base / "val" / "non_fire"),
                            val_ratio=args.val_ratio, prefix="nonfire")

    # Stats
    print("[4/4] Dataset summary:")
    print(f"      Train fire    : {ft}")
    print(f"      Train non-fire: {nt}")
    print(f"      Val fire      : {fv}")
    print(f"      Val non-fire  : {nv}")
    print(f"      Total         : {ft + nt + fv + nv}")

    # Cleanup
    if args.cleanup and raw_dir.exists():
        print("      Cleaning up extracted raw files ...")
        shutil.rmtree(raw_dir, ignore_errors=True)

    print("\nDataset preparation complete!")
    print(f"You can now run: python scripts/train.py --data-dir {args.out}")


if __name__ == "__main__":
    main()
