"""
Test script for CoolblueInstance dataloaders.

Usage:
    python testloaders.py                        # uses default config.yaml
    python testloaders.py --config my_cfg.yaml   # uses a custom config file

Config file format (YAML):
    path: datasets/sr
    sub_dirs:
      - coolblue_2024_12
      - coolblue_2025_01
    batch_size: 4
    img_size: [640, 640]
    num_classes: 80
"""

import argparse
import sys
from pathlib import Path

import yaml

from datasets.coolblue_instance import CoolblueInstance


DEFAULT_CONFIG = "loader_config.yaml"


def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        print(f"[ERROR] Config file not found: {path.resolve()}")
        sys.exit(1)

    with open(path) as f:
        cfg = yaml.safe_load(f)

    # --- required ---
    if "path" not in cfg:
        print("[ERROR] Config must contain a 'path' key pointing to the dataset root.")
        sys.exit(1)

    # --- defaults for optional keys ---
    cfg.setdefault("batch_size", 4)
    cfg.setdefault("img_size", [640, 640])
    cfg.setdefault("num_classes", 80)
    # sub_dirs: absence → use CoolblueInstance.DEFAULT_SUB_DIRS
    #           []      → scan ALL sub-folders
    #           [...]   → explicit whitelist

    return cfg


def main():
    parser = argparse.ArgumentParser(description="Test CoolblueInstance dataloaders.")
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help=f"Path to YAML config file (default: {DEFAULT_CONFIG})",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    root = cfg["path"]
    sub_dirs = cfg.get("sub_dirs")          # None if key absent
    batch_size = cfg["batch_size"]
    img_size = tuple(cfg["img_size"])
    num_classes = cfg["num_classes"]

    print(f"Dataset root : {root}")
    if sub_dirs is None:
        print("Sub-folders  : (using DEFAULT_SUB_DIRS from CoolblueInstance)")
    elif len(sub_dirs) == 0:
        print("Sub-folders  : ALL (no filtering)")
    else:
        print(f"Sub-folders  : {sub_dirs}")
    print(f"Batch size   : {batch_size}")
    print(f"Image size   : {img_size}")
    print(f"Num classes  : {num_classes}")
    print()

    # Initialize data module
    data = CoolblueInstance(
        path=root,
        batch_size=batch_size,
        img_size=img_size,
        num_classes=num_classes,
        sub_dirs=sub_dirs,
    )

    # Setup the datasets
    data.setup()

    # Dataset sizes
    n_train = len(data.train_dataset)
    n_val   = len(data.val_dataset)
    print(f"Train images : {n_train}")
    print(f"Val   images : {n_val}")

    if n_train == 0 or n_val == 0:
        print("\n[WARNING] One or both splits are empty — check your path and sub_dirs.")

    # Dataloader / batch counts
    train_loader = data.train_dataloader()
    val_loader   = data.val_dataloader()
    print(f"Train batches: {len(train_loader)}")
    print(f"Val   batches: {len(val_loader)}")


if __name__ == "__main__":
    main()