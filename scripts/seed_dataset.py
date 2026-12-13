"""Seed fashion product catalog + local images for the Visual & Multimodal Matcher."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.bootstrap import (  # noqa: F401
    HF_HIRES_DATASET,
    HF_METADATA_DATASET,
    seed_from_huggingface,
    seed_synthetic,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed fashion catalog and images.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--limit", type=int, default=360)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic offline Pillow image generator (intended for CI/tests).",
    )
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    images_dir = args.data_dir / "images"
    if images_dir.exists():
        for old_img in images_dir.glob("*"):
            if old_img.is_file():
                old_img.unlink()

    t0 = time.perf_counter()
    if args.synthetic:
        source_label = "synthetic (offline Pillow product generator)"
        catalog = seed_synthetic(args.data_dir, limit=args.limit)
    else:
        source_label = f"huggingface:{HF_METADATA_DATASET} (+ {HF_HIRES_DATASET})"
        catalog = seed_from_huggingface(args.data_dir, limit=args.limit)

    catalog_path = args.data_dir / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"[seed_dataset] Source: {source_label}")
    print(f"[seed_dataset] Saved {len(catalog)} items to {catalog_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
