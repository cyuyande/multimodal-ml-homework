#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify the result of organize_papers against ground-truth topic labels.

Usage:
    python scripts/verify_organize.py --root data/demo_messy \
        --ground-truth docs/logs/demo_messy_groundtruth.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify organized PDF placement against ground truth")
    ap.add_argument("--root", required=True, help="Root directory that was organized")
    ap.add_argument("--ground-truth", required=True, help="JSON list with filename & ground_truth_topic")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    items = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))

    correct, total = 0, 0
    for m in items:
        gt = m["ground_truth_topic"]
        placed = None
        for folder in sorted(root.iterdir()):
            if folder.is_dir() and (folder / m["filename"]).exists():
                placed = folder.name
                break
        ok = placed == gt
        correct += int(ok)
        total += 1
        print(f"{m['filename']}  gold={gt:<11} -> moved_to={str(placed):<11} [{'OK' if ok else 'MISS'}]")

    print(f"\nAccuracy: {correct}/{total} = {correct / total * 100:.2f}%")
    return 0 if correct == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
