"""Lightweight pairwise metadata re-ranking layer over FAISS candidates."""

from __future__ import annotations

from dataclasses import dataclass
from app.schemas import ParsedIntent, ProductItem, SearchResultItem

# Related color groups so partial hue matches receive soft credit over unrelated hues.
COLOR_FAMILIES: dict[str, set[str]] = {
    "dark_neutrals": {"black", "grey", "navy"},
    "cool_blues": {"navy", "blue"},
    "warm_neutrals": {"brown", "beige", "white"},
    "warm_accents": {"red", "orange", "pink", "yellow"},
}


@dataclass(frozen=True)
class CandidateHit:
    item: ProductItem
    clip_score: float
    baseline_rank: int


def _color_similarity(candidate_color: str, target_colors: list[str]) -> float:
    cand = candidate_color.lower()
    if cand in target_colors:
        return 1.0
    for group in COLOR_FAMILIES.values():
        if cand in group and any(tc in group for tc in target_colors):
            return 0.45
    return -0.45


def score_candidate_attributes(
    item: ProductItem, intent: ParsedIntent
) -> tuple[float, list[str]]:
    """Compute bounded [-1, 1] metadata alignment score and matched attribute tags."""
    score = 0.0
    matched: list[str] = []
    checks = 0
    satisfied = 0

    if intent.target_categories:
        checks += 1
        if item.category.lower() in intent.target_categories:
            score += 0.45
            satisfied += 1
            matched.append(f"category:{item.category}")
        else:
            score -= 0.40

    if intent.target_styles:
        checks += 1
        if item.style.lower() in intent.target_styles:
            score += 0.35
            satisfied += 1
            matched.append(f"style:{item.style}")
        else:
            score -= 0.25

    if intent.target_colors:
        checks += 1
        c_sim = _color_similarity(item.color, intent.target_colors)
        if c_sim > 0:
            score += 0.35 * c_sim
            if c_sim >= 0.99:
                satisfied += 1
                matched.append(f"color:{item.color}")
            else:
                matched.append(f"color~:{item.color}")
        else:
            score -= 0.20

    if intent.tone_shift == "darker":
        checks += 1
        if item.tone == "dark":
            score += 0.28
            satisfied += 1
            matched.append("tone:dark")
        elif item.tone == "light":
            score -= 0.28
    elif intent.tone_shift == "lighter":
        checks += 1
        if item.tone == "light":
            score += 0.28
            satisfied += 1
            matched.append("tone:light")
        elif item.tone == "dark":
            score -= 0.28

    # Joint-constraint pairwise synergy: satisfying multiple active constraints simultaneously
    if checks >= 2 and satisfied == checks:
        score += 0.18
    elif checks >= 2 and satisfied == 0:
        score -= 0.12

    bounded = max(-1.0, min(1.0, score))
    return round(bounded, 4), matched


def rerank_candidates(
    candidates: list[CandidateHit],
    intent: ParsedIntent,
    rerank_weight: float = 0.22,
    apply_rerank: bool = True,
    top_k: int = 12,
) -> list[SearchResultItem]:
    """Apply pairwise attribute comparison and score fusion over FAISS top-K pool."""
    if not candidates:
        return []

    has_constraints = bool(
        intent.target_categories
        or intent.target_styles
        or intent.target_colors
        or intent.tone_shift
    )

    # First compute per-candidate attribute alignment
    scored: list[tuple[CandidateHit, float, list[str]]] = []
    for hit in candidates:
        attr_score, matched = score_candidate_attributes(hit.item, intent)
        scored.append((hit, attr_score, matched))

    # Pairwise margin adjustment: compare each candidate's attribute alignment against
    # the local candidate pool average so items satisfying multi-attribute shifts outrank
    # unaligned high-norm CLIP neighbors.
    mean_attr = sum(a for _, a, _ in scored) / len(scored)
    effective_weight = rerank_weight if (apply_rerank and has_constraints) else 0.0

    combined: list[tuple[float, CandidateHit, float, list[str]]] = []
    for hit, attr_score, matched in scored:
        pairwise_adj = 0.15 * (attr_score - mean_attr) if has_constraints else 0.0
        effective_attr = max(-1.0, min(1.0, attr_score + pairwise_adj))
        final_score = (1.0 - effective_weight) * hit.clip_score + effective_weight * effective_attr
        combined.append((final_score, hit, attr_score, matched))

    if apply_rerank and has_constraints:
        combined.sort(key=lambda row: (row[0], row[1].clip_score, -row[1].baseline_rank), reverse=True)
    else:
        combined.sort(key=lambda row: row[1].baseline_rank)

    results: list[SearchResultItem] = []
    for final_rank, (final_score, hit, attr_score, matched) in enumerate(
        combined[:top_k], start=1
    ):
        item = hit.item
        results.append(
            SearchResultItem(
                id=item.id,
                title=item.title,
                category=item.category,
                color=item.color,
                style=item.style,
                tone=item.tone,
                price=item.price,
                image_url=item.image_url,
                clip_score=round(hit.clip_score, 4),
                attribute_score=round(attr_score, 4),
                final_score=round(final_score, 4),
                baseline_rank=hit.baseline_rank,
                final_rank=final_rank,
                rank_delta=hit.baseline_rank - final_rank,
                matched_attributes=matched,
            )
        )
    return results
