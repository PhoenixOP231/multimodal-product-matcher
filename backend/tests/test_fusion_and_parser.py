"""Tests for weighted multimodal vector fusion and intent parsing."""

from __future__ import annotations

import numpy as np
import pytest

from app.encoder import l2_normalize
from app.query_parser import parse_query_intent
from app.search_service import fuse_embeddings


def test_l2_normalize_unit_and_zero() -> None:
    unit = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert np.isclose(np.linalg.norm(unit), 1.0, atol=1e-6)
    assert np.allclose(unit, [0.6, 0.8], atol=1e-6)

    zero = l2_normalize(np.zeros(4, dtype=np.float32))
    assert np.allclose(zero, np.zeros(4, dtype=np.float32))


def test_fuse_embeddings_weights() -> None:
    v_img = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_txt = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    pure_img, mode_i = fuse_embeddings(v_img, v_txt, fusion_weight=0.0)
    assert mode_i == "multimodal"
    assert np.allclose(pure_img, v_img, atol=1e-6)

    pure_txt, mode_t = fuse_embeddings(v_img, v_txt, fusion_weight=1.0)
    assert mode_t == "multimodal"
    assert np.allclose(pure_txt, v_txt, atol=1e-6)

    blended, mode_b = fuse_embeddings(v_img, v_txt, fusion_weight=0.4)
    assert mode_b == "multimodal"
    assert np.isclose(np.linalg.norm(blended), 1.0, atol=1e-6)
    assert blended[0] > blended[1] > 0.0

    img_only, mode_io = fuse_embeddings(v_img, None, fusion_weight=0.5)
    assert mode_io == "image"
    assert np.allclose(img_only, v_img)

    txt_only, mode_to = fuse_embeddings(None, v_txt, fusion_weight=0.5)
    assert mode_to == "text"
    assert np.allclose(txt_only, v_txt)

    with pytest.raises(ValueError):
        fuse_embeddings(None, None, fusion_weight=0.5)


def test_parse_query_intent_compound_and_anchor_preservation() -> None:
    intent1 = parse_query_intent("same jacket but formal", anchor_category="jacket", has_image=True)
    assert intent1.preserve_category is True
    assert intent1.target_categories == ["jacket"]
    assert intent1.target_styles == ["formal"]

    # Modifier without garment keyword preserves inferred anchor category
    intent2 = parse_query_intent("darker color", anchor_category="shirt", has_image=True)
    assert intent2.preserve_category is True
    assert intent2.target_categories == ["shirt"]
    assert intent2.tone_shift == "darker"

    # Compound aliases should claim longest match cleanly ("dress shirt" -> shirt, not dress;
    # "navy blue" -> navy, not duplicate blue).
    intent3 = parse_query_intent("navy blue dress shirt", anchor_category=None, has_image=False)
    assert intent3.target_categories == ["shirt"]
    assert intent3.target_colors == ["navy"]
