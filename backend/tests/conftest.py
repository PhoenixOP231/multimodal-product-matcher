"""Shared offline fixtures for backend unit and API tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.encoder import l2_normalize
from app.index_store import FaissIndexStore
from app.schemas import ProductItem
from app.search_service import SearchService


class FakeClipEncoder:
    """Deterministic lightweight CLIP encoder double for fast offline testing."""

    model_name = "ViT-B-32"
    pretrained = "laion2b_s34b_b79k"
    device = "cpu"
    embedding_dim = 16

    CATEGORY_DIM = {
        "jacket": 0,
        "shirt": 1,
        "trousers": 2,
        "shoes": 3,
        "dress": 4,
    }
    STYLE_DIM = {
        "formal": 5,
        "casual": 6,
        "sports": 7,
    }
    COLOR_DIM = {
        "black": 8,
        "navy": 9,
        "white": 10,
        "beige": 11,
        "red": 12,
    }

    def encode_item_attributes(self, category: str, color: str, style: str) -> np.ndarray:
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        if category in self.CATEGORY_DIM:
            vec[self.CATEGORY_DIM[category]] += 2.0
        if style in self.STYLE_DIM:
            vec[self.STYLE_DIM[style]] += 1.2
        if color in self.COLOR_DIM:
            vec[self.COLOR_DIM[color]] += 1.0
        return l2_normalize(vec)

    def encode_image(self, image: Image.Image) -> np.ndarray:
        # Map dominant image RGB brightness/hue to predictable test embeddings:
        # Dark blue/black square -> casual jacket; bright white -> casual shirt.
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        mean_rgb = arr.mean(axis=(0, 1))
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        # Default visual anchor behaves like a casual jacket unless strongly light
        if float(mean_rgb.mean()) > 210.0:
            vec[self.CATEGORY_DIM["shirt"]] = 2.0
            vec[self.STYLE_DIM["casual"]] = 1.0
            vec[self.COLOR_DIM["white"]] = 1.0
        else:
            vec[self.CATEGORY_DIM["jacket"]] = 2.0
            vec[self.STYLE_DIM["casual"]] = 1.2
            vec[self.COLOR_DIM["beige"]] = 0.8
        return l2_normalize(vec)

    def encode_text(self, text: str) -> np.ndarray:
        t = text.lower()
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        for cat, dim in self.CATEGORY_DIM.items():
            if cat in t:
                vec[dim] += 1.8
        for sty, dim in self.STYLE_DIM.items():
            if sty in t:
                vec[dim] += 1.6
        for col, dim in self.COLOR_DIM.items():
            if col in t:
                vec[dim] += 1.4
        if "darker" in t or "dark" in t:
            vec[self.COLOR_DIM["black"]] += 1.4
            vec[self.COLOR_DIM["navy"]] += 1.0
        if np.linalg.norm(vec) <= 1e-6:
            digest = int(hashlib.md5(t.encode("utf-8")).hexdigest()[:8], 16)
            vec[digest % self.embedding_dim] = 1.0
        return l2_normalize(vec)

    def infer_category(
        self, image_vec: np.ndarray, categories: list[str]
    ) -> tuple[str | None, float]:
        best_cat = None
        best_score = -1.0
        for cat in sorted({c.lower() for c in categories}):
            dim = self.CATEGORY_DIM.get(cat)
            score = float(image_vec[dim]) if dim is not None else 0.0
            if score > best_score:
                best_score = score
                best_cat = cat
        return best_cat, max(0.0, min(1.0, best_score))


@pytest.fixture
def sample_items() -> list[ProductItem]:
    return [
        ProductItem(
            id="j_casual_beige",
            title="Beige Casual Bomber Jacket",
            category="jacket",
            color="beige",
            style="casual",
            tone="light",
            price=140.0,
            image_url="/images/j_casual_beige.jpg",
        ),
        ProductItem(
            id="j_formal_black",
            title="Black Tailored Wool Blazer",
            category="jacket",
            color="black",
            style="formal",
            tone="dark",
            price=240.0,
            image_url="/images/j_formal_black.jpg",
        ),
        ProductItem(
            id="j_formal_navy",
            title="Navy Single-Breasted Jacket",
            category="jacket",
            color="navy",
            style="formal",
            tone="dark",
            price=220.0,
            image_url="/images/j_formal_navy.jpg",
        ),
        ProductItem(
            id="s_formal_black",
            title="Black Formal Dress Shirt",
            category="shirt",
            color="black",
            style="formal",
            tone="dark",
            price=95.0,
            image_url="/images/s_formal_black.jpg",
        ),
        ProductItem(
            id="t_formal_navy",
            title="Navy Pleated Wool Trousers",
            category="trousers",
            color="navy",
            style="formal",
            tone="dark",
            price=130.0,
            image_url="/images/t_formal_navy.jpg",
        ),
        ProductItem(
            id="sh_casual_white",
            title="White Minimalist Sneakers",
            category="shoes",
            color="white",
            style="casual",
            tone="light",
            price=110.0,
            image_url="/images/sh_casual_white.jpg",
        ),
    ]


@pytest.fixture
def populated_service(sample_items: list[ProductItem]) -> SearchService:
    encoder = FakeClipEncoder()
    embeddings = np.vstack(
        [
            encoder.encode_item_attributes(item.category, item.color, item.style)
            for item in sample_items
        ]
    )
    store = FaissIndexStore(embedding_dim=encoder.embedding_dim)
    store.build(sample_items, embeddings)
    return SearchService(encoder=encoder, index_store=store, rerank_weight=0.25)
