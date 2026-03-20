"""
Scan /var/data/workspaces/gcorvi/datasets for missing, blank, or broken image references.
Usage: python scan_dataset.py
"""

import os
import json
import csv
import pathlib
import sys
from collections import defaultdict

DATASET_ROOT = pathlib.Path("/var/data/workspaces/gcorvi/datasets/coolblue_2024_11")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

issues = defaultdict(list)


def check_path(p: pathlib.Path, source: str):
    name = p.name
    if not name or not name.strip():
        issues["blank_filename"].append(f"[{source}] blank/whitespace filename: '{p}'")
    elif not p.exists():
        issues["missing_file"].append(f"[{source}] file not found: '{p}'")
    elif p.stat().st_size == 0:
        issues["empty_file"].append(f"[{source}] zero-byte file: '{p}'")


# ── 1. Walk all image files directly on disk ────────────────────────────────
print("Scanning image files on disk...")
all_images = []
for root, dirs, files in os.walk(DATASET_ROOT):
    # skip hidden dirs
    dirs[:] = [d for d in dirs if not d.startswith(".")]
    for fname in files:
        fpath = pathlib.Path(root) / fname
        if fpath.suffix.lower() in IMAGE_EXTENSIONS:
            all_images.append(fpath)
            if not fname.strip() or fname.startswith(" "):
                issues["blank_filename"].append(
                    f"[disk] suspicious filename: '{fpath}'"
                )
            if fpath.stat().st_size == 0:
                issues["empty_file"].append(f"[disk] zero-byte image: '{fpath}'")

print(f"  Found {len(all_images)} image files on disk.\n")


# ── 2. Scan CSV annotation files ─────────────────────────────────────────────
print("Scanning CSV annotation files...")
csv_files = list(DATASET_ROOT.rglob("*.csv"))
print(f"  Found {len(csv_files)} CSV files.")
for csv_path in csv_files:
    print(f"  Checking: {csv_path}")
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            # look for columns that likely hold image paths/filenames
            img_cols = [
                c for c in (reader.fieldnames or [])
                if any(k in c.lower() for k in ("image", "file", "path", "img", "filename", "rgb"))
            ]
            for row_num, row in enumerate(reader, start=2):
                for col in img_cols:
                    val = row.get(col, "").strip()
                    if not val:
                        issues["blank_annotation"].append(
                            f"[{csv_path.name}] row {row_num}, col '{col}': blank value"
                        )
                    else:
                        # resolve relative paths against the CSV's parent dir
                        candidate = pathlib.Path(val)
                        if not candidate.is_absolute():
                            candidate = csv_path.parent / val
                        if not candidate.exists():
                            issues["missing_file"].append(
                                f"[{csv_path.name}] row {row_num}, col '{col}': not found → '{val}'"
                            )
    except Exception as e:
        issues["parse_error"].append(f"Could not read {csv_path}: {e}")


# ── 3. Scan JSON annotation files ────────────────────────────────────────────
print("\nScanning JSON annotation files...")
json_files = list(DATASET_ROOT.rglob("*.json"))
print(f"  Found {len(json_files)} JSON files.")
for json_path in json_files:
    print(f"  Checking: {json_path}")
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)

        # COCO-style: {"images": [{"file_name": "...", "id": ...}, ...]}
        image_list = None
        if isinstance(data, dict) and "images" in data:
            image_list = data["images"]
        elif isinstance(data, list):
            image_list = data

        if image_list:
            for entry in image_list:
                if not isinstance(entry, dict):
                    continue
                for key in ("file_name", "filename", "path", "image_path", "img_path"):
                    val = entry.get(key, "")
                    if val is None:
                        val = ""
                    val = str(val).strip()
                    if not val:
                        issues["blank_annotation"].append(
                            f"[{json_path.name}] entry id={entry.get('id', '?')}, key '{key}': blank"
                        )
                    else:
                        candidate = pathlib.Path(val)
                        if not candidate.is_absolute():
                            candidate = json_path.parent / val
                        if not candidate.exists():
                            issues["missing_file"].append(
                                f"[{json_path.name}] id={entry.get('id', '?')}: not found → '{val}'"
                            )
    except Exception as e:
        issues["parse_error"].append(f"Could not read {json_path}: {e}")


# ── 4. Report ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SCAN RESULTS")
print("=" * 60)

total_issues = sum(len(v) for v in issues.values())
if total_issues == 0:
    print("No issues found.")
else:
    categories = {
        "blank_filename":   "Blank / whitespace filenames",
        "blank_annotation": "Blank entries in annotation files",
        "missing_file":     "Referenced files not found on disk",
        "empty_file":       "Zero-byte files",
        "parse_error":      "Files that could not be parsed",
    }
    for key, label in categories.items():
        items = issues.get(key, [])
        if not items:
            continue
        print(f"\n[{label}] — {len(items)} issue(s)")
        for item in items[:50]:   # cap output at 50 per category
            print(f"  {item}")
        if len(items) > 50:
            print(f"  ... and {len(items) - 50} more (check full log)")

    print(f"\nTotal issues found: {total_issues}")

    # write full report to file
    report_path = pathlib.Path("dataset_scan_report.txt")
    with open(report_path, "w") as f:
        for key, label in categories.items():
            items = issues.get(key, [])
            if not items:
                continue
            f.write(f"\n{'='*60}\n{label} ({len(items)})\n{'='*60}\n")
            for item in items:
                f.write(f"  {item}\n")
    print(f"\nFull report saved to: {report_path.resolve()}")

sys.exit(1 if total_issues > 0 else 0)