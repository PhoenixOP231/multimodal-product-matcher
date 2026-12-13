"""Orchestration service for multimodal vector fusion, anchor inference, and re-ranking."""

from __future__ import annotations

import time
from typing import Literal
import numpy as np
from PIL import Image

from app.encoder import EncoderProtocol, l2_normalize
from app.index_store import FaissIndexStore
from app.query_parser import parse_query_intent
from app.reranker import CandidateHit, rerank_candidates
from app.schemas import ProductItem, SearchQueryMeta, SearchResponse


def fuse_embeddings(
    image_vec: np.ndarray | None,
    text_vec: np.ndarray | None,
    fusion_weight: float,
) -> tuple[np.ndarray, Literal["image", "text", "multimodal"]]:
    """Combine normalized image and text vectors via weighted arithmetic."""
    alpha = max(0.0, min(1.0, float(fusion_weight)))
    if image_vec is not None and text_vec is not None:
        img_u = l2_normalize(image_vec)
        txt_u = l2_normalize(text_vec)
        blended = (1.0 - alpha) * img_u + alpha * txt_u
        return l2_normalize(blended), "multimodal"
    if image_vec is not None:
        return l2_normalize(image_vec), "image"
    if text_vec is not None:
        return l2_normalize(text_vec), "text"
    raise ValueError("At least one of image_vec or text_vec must be provided")


class SearchService:
    """High-level retrieval service connecting OpenCLIP, FAISS, and metadata re-ranking."""

    def __init__(
        self,
        encoder: EncoderProtocol,
        index_store: FaissIndexStore,
        rerank_weight: float = 0.22,
    ) -> None:
        self.encoder = encoder
        self.index_store = index_store
        self.rerank_weight = rerank_weight

    def _resolve_anchor_category(
        self,
        image_vec: np.ndarray | None,
        ref_item: ProductItem | None,
    ) -> str | None:
        if ref_item is not None:
            return ref_item.category
        if image_vec is None or not self.index_store.is_ready:
            return None

        categories = self.index_store.facets().categories
        zs_cat, zs_conf = self.encoder.infer_category(image_vec, categories)
        if zs_cat is not None and zs_conf >= 0.22:
            return zs_cat

        # Fallback to top-1 visual nearest neighbor when zero-shot CLIP confidence is low
        nn_hits = self.index_store.search(image_vec, top_k=1)
        if nn_hits:
            return nn_hits[0][0].category
        return zs_cat

    def search(
        self,
        *,
        image: Image.Image | None = None,
        reference_item_id: str | None = None,
        text: str | None = None,
        fusion_weight: float = 0.35,
        rerank: bool = True,
        top_k: int = 12,
        category_filter: str | None = None,
    ) -> SearchResponse:
        if not self.index_store.is_ready:
            raise RuntimeError("FAISS index is not built. Run scripts/build_index.py first.")

        t0 = time.perf_counter()
        clean_text = (text or "").strip() or None

        ref_item: ProductItem | None = None
        image_vec: np.ndarray | None = None

        if image is not None:
            image_vec = self.encoder.encode_image(image)
        elif reference_item_id is not None:
            ref_item = self.index_store.get_item(reference_item_id)
            if ref_item is None:
                raise KeyError(f"Unknown reference_item_id: {reference_item_id}")
            image_vec = self.index_store.get_embedding_by_id(reference_item_id)
            if image_vec is None:
                raise RuntimeError("Cached item embeddings unavailable; rebuild index.")

        text_vec = self.encoder.encode_text(clean_text) if clean_text else None
        query_vec, mode = fuse_embeddings(image_vec, text_vec, fusion_weight)

        anchor_category = self._resolve_anchor_category(image_vec, ref_item)
        intent = parse_query_intent(
            clean_text,
            anchor_category=anchor_category,
            has_image=image_vec is not None,
        )

        clean_filter = category_filter.strip().lower() if category_filter else None
        pool_k = (
            self.index_store.total_items
            if clean_filter
            else min(self.index_store.total_items, max(top_k * 5, 60))
        )
        raw_hits = self.index_store.search(query_vec, top_k=pool_k)

        candidates: list[CandidateHit] = []
        rank_counter = 0
        for item, clip_score in raw_hits:
            if reference_item_id and item.id == reference_item_id:
                continue
            if clean_filter and item.category.lower() != clean_filter:
                continue
            rank_counter += 1
            candidates.append(
                CandidateHit(item=item, clip_score=clip_score, baseline_rank=rank_counter)
            )

        results = rerank_candidates(
            candidates,
            intent=intent,
            rerank_weight=self.rerank_weight,
            apply_rerank=rerank,
            top_k=top_k,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return SearchResponse(
            query=SearchQueryMeta(
                mode=mode,
                text=clean_text,
                reference_item_id=reference_item_id,
                fusion_weight=round(float(fusion_weight), 3),
                rerank=rerank,
                latency_ms=latency_ms,
                parsed_intent=intent,
            ),
            results=results,
        )
