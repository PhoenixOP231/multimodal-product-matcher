"""FAISS IndexFlatIP storage, persistence, and catalog metadata lookup."""

from __future__ import annotations

import json
from pathlib import Path
import faiss
import numpy as np
from app.encoder import l2_normalize
from app.schemas import CatalogFacets, ProductItem


class FaissIndexStore:
    """Manages normalized float32 embeddings inside FAISS IndexFlatIP."""

    def __init__(self, embedding_dim: int = 512) -> None:
        self.embedding_dim = embedding_dim
        self.index: faiss.IndexFlatIP | None = None
        self.items: list[ProductItem] = []
        self.embeddings: np.ndarray | None = None
        self._id_to_idx: dict[str, int] = {}

    @property
    def is_ready(self) -> bool:
        return self.index is not None and self.index.ntotal > 0 and len(self.items) == self.index.ntotal

    @property
    def total_items(self) -> int:
        return len(self.items)

    def build(self, items: list[ProductItem], embeddings: np.ndarray) -> None:
        if len(items) != len(embeddings):
            raise ValueError(f"Item count ({len(items)}) != embedding count ({len(embeddings)})")
        if len(items) == 0:
            raise ValueError("Cannot build empty FAISS index")

        vecs = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        unit_vecs = np.ascontiguousarray(vecs / norms, dtype=np.float32)

        self.embedding_dim = int(unit_vecs.shape[1])
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(unit_vecs)

        self.index = index
        self.items = list(items)
        self.embeddings = unit_vecs
        self._id_to_idx = {item.id: idx for idx, item in enumerate(self.items)}

    def save(self, index_dir: Path) -> None:
        if not self.is_ready or self.index is None or self.embeddings is None:
            raise RuntimeError("Cannot save uninitialized FAISS index")
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / "products.faiss"))
        np.save(str(index_dir / "embeddings.npy"), self.embeddings)
        payload = [item.model_dump() for item in self.items]
        (index_dir / "metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, index_dir: Path) -> bool:
        faiss_path = index_dir / "products.faiss"
        meta_path = index_dir / "metadata.json"
        emb_path = index_dir / "embeddings.npy"
        if not faiss_path.exists() or not meta_path.exists():
            return False

        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        items = [ProductItem(**row) for row in raw_meta]
        index = faiss.read_index(str(faiss_path))
        if index.ntotal != len(items):
            raise ValueError(
                f"Corrupt index state: faiss ntotal={index.ntotal} != metadata={len(items)}"
            )

        self.index = index
        self.embedding_dim = int(index.d)
        self.items = items
        self._id_to_idx = {item.id: idx for idx, item in enumerate(items)}
        self.embeddings = (
            np.load(str(emb_path)).astype(np.float32) if emb_path.exists() else None
        )
        return True

    def get_item(self, item_id: str) -> ProductItem | None:
        idx = self._id_to_idx.get(item_id)
        return self.items[idx] if idx is not None else None

    def get_embedding_by_id(self, item_id: str) -> np.ndarray | None:
        idx = self._id_to_idx.get(item_id)
        if idx is None or self.embeddings is None:
            return None
        return self.embeddings[idx]

    def facets(self) -> CatalogFacets:
        return CatalogFacets(
            categories=sorted({item.category for item in self.items}),
            colors=sorted({item.color for item in self.items}),
            styles=sorted({item.style for item in self.items}),
        )

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[ProductItem, float]]:
        if not self.is_ready or self.index is None:
            raise RuntimeError("FAISS index is not loaded")

        k = min(max(1, top_k), self.index.ntotal)
        unit = l2_normalize(query_vec).reshape(1, -1)
        scores, indices = self.index.search(np.ascontiguousarray(unit, dtype=np.float32), k)

        hits: list[tuple[ProductItem, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.items):
                continue
            hits.append((self.items[idx], float(score)))
        return hits
