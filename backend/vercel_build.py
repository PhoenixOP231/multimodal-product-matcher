"""Vercel build script: materializes catalog, FAISS index, and OpenCLIP cache inside backend/."""

from __future__ import annotations

import json
import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent
HF_CACHE = BACKEND_ROOT / ".hf_cache"
DATA_DIR = BACKEND_ROOT / "vercel_data"

HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")

from app.bootstrap import build_faiss_index, seed_from_huggingface, seed_synthetic  # noqa: E402


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    limit = int(os.environ.get("VERCEL_CATALOG_LIMIT", "180"))
    try:
        catalog = seed_from_huggingface(DATA_DIR, limit=limit)
        print(f"[vercel_build] Seeded {len(catalog)} real items from HuggingFace")
    except Exception as exc:
        print(f"[vercel_build] HuggingFace fetch failed ({exc}); falling back to synthetic")
        catalog = seed_synthetic(DATA_DIR, limit=limit)

    (DATA_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    count, dim = build_faiss_index(DATA_DIR, device="cpu", batch_size=32)
    print(f"[vercel_build] Built FAISS index ({count} items, dim={dim}) and cached OpenCLIP weights")


if __name__ == "__main__":
    main()
