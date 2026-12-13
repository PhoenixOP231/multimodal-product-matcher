"""Encode catalog product images with OpenCLIP ViT-B-32 and persist FAISS IndexFlatIP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.encoder import ClipEncoder
from app.index_store import FaissIndexStore
from app.schemas import ProductItem


def build_index(data_dir: Path, batch_size: int = 32) -> tuple[int, int, float]:
    cfg = get_settings()
    catalog_path = data_dir / "catalog.json"
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Missing catalog at {catalog_path}. Run scripts/seed_dataset.py first."
        )

    raw_items = json.loads(catalog_path.read_text(encoding="utf-8"))
    items = [ProductItem(**row) for row in raw_items]
    if not items:
        raise ValueError("Catalog is empty; cannot build FAISS index.")

    images: list[Image.Image] = []
    valid_items: list[ProductItem] = []
    for item in items:
        filename = Path(item.image_url).name
        img_path = data_dir / "images" / filename
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            images.append(im.convert("RGB"))
        valid_items.append(item)

    if not valid_items:
        raise RuntimeError(f"No readable images found in {data_dir / 'images'}")

    t0 = time.perf_counter()
    encoder = ClipEncoder(
        model_name=cfg.openclip_model,
        pretrained=cfg.openclip_pretrained,
    )
    embeddings = encoder.encode_images_batch(images, batch_size=batch_size)

    store = FaissIndexStore(embedding_dim=int(embeddings.shape[1]))
    store.build(valid_items, embeddings)
    store.save(data_dir / "index")
    elapsed = time.perf_counter() - t0
    return store.total_items, store.embedding_dim, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS IndexFlatIP from catalog images.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    count, dim, elapsed = build_index(args.data_dir, batch_size=args.batch_size)
    print(f"[build_index] Indexed {count} items (dim={dim}) into {args.data_dir / 'index'} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
