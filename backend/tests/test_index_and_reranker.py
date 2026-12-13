"""Tests for FAISS IndexFlatIP persistence, search, and metadata re-ranking."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from app.index_store import FaissIndexStore
from app.query_parser import parse_query_intent
from app.reranker import CandidateHit, rerank_candidates
from app.schemas import ProductItem
from app.search_service import SearchService


def test_faiss_save_load_roundtrip(tmp_path: Path, sample_items: list[ProductItem]) -> None:
    rng = np.random.default_rng(123)
    raw_vecs = rng.normal(size=(len(sample_items), 16)).astype(np.float32)

    store = FaissIndexStore(embedding_dim=16)
    store.build(sample_items, raw_vecs)
    store.save(tmp_path)

    reloaded = FaissIndexStore(embedding_dim=16)
    assert reloaded.load(tmp_path) is True
    assert reloaded.is_ready is True
    assert reloaded.total_items == len(sample_items)

    hits = reloaded.search(raw_vecs[0], top_k=2)
    assert hits[0][0].id == sample_items[0].id
    assert np.isclose(hits[0][1], 1.0, atol=1e-5)


def test_reranker_promotes_attribute_aligned_candidate(sample_items: list[ProductItem]) -> None:
    # Simulate a shirt outlier beating a formal jacket on raw CLIP similarity
    candidates = [
        CandidateHit(item=sample_items[3], clip_score=0.45, baseline_rank=1),  # s_formal_black
        CandidateHit(item=sample_items[0], clip_score=0.42, baseline_rank=2),  # j_casual_beige
        CandidateHit(item=sample_items[1], clip_score=0.40, baseline_rank=3),  # j_formal_black
    ]
    intent = parse_query_intent("same jacket but formal", anchor_category="jacket", has_image=True)
    reranked = rerank_candidates(candidates, intent=intent, rerank_weight=0.25, apply_rerank=True, top_k=3)

    assert reranked[0].id == "j_formal_black"
    assert reranked[0].rank_delta == 2
    assert "category:jacket" in reranked[0].matched_attributes
    assert "style:formal" in reranked[0].matched_attributes


def test_uploaded_image_infers_anchor_category(populated_service: SearchService) -> None:
    # Dark image triggers FakeClipEncoder -> "jacket" anchor
    img = Image.new("RGB", (64, 64), (40, 45, 55))
    resp = populated_service.search(
        image=img,
        text="darker color",
        fusion_weight=0.35,
        rerank=True,
        top_k=3,
    )
    assert resp.query.mode == "multimodal"
    assert resp.query.parsed_intent.inferred_anchor_category == "jacket"
    assert resp.query.parsed_intent.preserve_category is True
    assert resp.results[0].category == "jacket"
    assert resp.results[0].tone == "dark"
