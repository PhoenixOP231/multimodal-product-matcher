"""Deterministic query modifier parser for multimodal fashion retrieval."""

from __future__ import annotations

import re
from typing import Literal
from app.schemas import ParsedIntent

CATEGORY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "jacket": ("jacket", "jackets", "blazer", "blazers", "coat", "coats", "outerwear", "bomber"),
    "shirt": ("shirt", "shirts", "button-down", "button down", "dress shirt", "polo"),
    "tshirt": ("tshirt", "tshirts", "t-shirt", "t-shirts", "tee", "tees", "top", "tops"),
    "trousers": ("trouser", "trousers", "pants", "chinos", "slacks"),
    "jeans": ("jean", "jeans", "denim"),
    "dress": ("dress", "dresses", "gown"),
    "kurta": ("kurta", "kurtas", "tunic"),
    "shoes": (
        "shoe",
        "shoes",
        "sneaker",
        "sneakers",
        "footwear",
        "loafers",
        "boots",
        "heels",
        "sandals",
        "flats",
    ),
    "handbag": ("handbag", "handbags", "bag", "bags", "tote", "clutch", "backpack"),
    "watch": ("watch", "watches", "timepiece"),
    "sweater": ("sweater", "sweaters", "hoodie", "hoodies", "sweatshirt", "cardigan", "knitwear"),
}

COLOR_SYNONYMS: dict[str, tuple[str, ...]] = {
    "black": ("black", "onyx", "jet", "ebony"),
    "navy": ("navy", "navy blue", "midnight blue", "midnight"),
    "blue": ("blue", "cobalt", "indigo", "denim blue", "sky blue"),
    "white": ("white", "ivory", "cream", "off-white", "off white"),
    "grey": ("grey", "gray", "charcoal", "slate", "silver", "ash"),
    "brown": ("brown", "tan", "camel", "khaki", "espresso", "chocolate"),
    "beige": ("beige", "sand", "taupe", "oatmeal"),
    "red": ("red", "crimson", "maroon", "burgundy", "wine", "scarlet"),
    "green": ("green", "olive", "sage", "emerald", "forest"),
    "pink": ("pink", "rose", "blush", "magenta"),
    "yellow": ("yellow", "mustard", "gold"),
    "purple": ("purple", "lavender", "plum", "violet"),
    "orange": ("orange", "rust", "terracotta"),
}

STYLE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "formal": ("formal", "tailored", "office", "business", "evening", "dressy", "smart", "workwear"),
    "casual": ("casual", "everyday", "relaxed", "weekend", "chill"),
    "sports": ("sports", "sporty", "athletic", "gym", "running", "active", "activewear"),
    "ethnic": ("ethnic", "traditional", "festive"),
}

DARKER_CUES = ("darker", "dark", "deeper", "moodier", "midnight", "charcoal")
LIGHTER_CUES = ("lighter", "light", "brighter", "bright", "pastel", "pale")
PRESERVE_CUES = ("same", "similar", "like this", "keep", "but", "version", "alternative", "color", "tone", "shade")


def _match_synonyms(text_lower: str, table: dict[str, tuple[str, ...]]) -> list[str]:
    # Sort all (alias, canonical) pairs longest-first so compound terms like
    # "dress shirt", "denim jacket", or "navy blue" claim their span first.
    pairs: list[tuple[str, str]] = [
        (alias, canonical)
        for canonical, aliases in table.items()
        for alias in aliases
    ]
    pairs.sort(key=lambda pair: len(pair[0]), reverse=True)

    scratch = text_lower
    matched: list[str] = []
    for alias, canonical in pairs:
        pattern = rf"\b{re.escape(alias)}\b"
        if re.search(pattern, scratch):
            if canonical not in matched:
                matched.append(canonical)
            scratch = re.sub(pattern, " ", scratch)
    return matched


def parse_query_intent(
    text: str | None,
    anchor_category: str | None = None,
    has_image: bool = False,
) -> ParsedIntent:
    """Extract target category, color, style, and tone constraints from modifier text."""
    clean = (text or "").strip().lower()
    if not clean:
        return ParsedIntent(
            preserve_category=has_image and anchor_category is not None,
            inferred_anchor_category=anchor_category,
            target_categories=[anchor_category] if has_image and anchor_category else [],
        )

    target_categories = _match_synonyms(clean, CATEGORY_SYNONYMS)
    target_colors = _match_synonyms(clean, COLOR_SYNONYMS)
    target_styles = _match_synonyms(clean, STYLE_SYNONYMS)

    tone_shift: Literal["darker", "lighter"] | None = None
    if any(re.search(rf"\b{re.escape(cue)}\b", clean) for cue in DARKER_CUES):
        tone_shift = "darker"
    elif any(re.search(rf"\b{re.escape(cue)}\b", clean) for cue in LIGHTER_CUES):
        tone_shift = "lighter"

    preserve_category = False
    if has_image and anchor_category:
        if not target_categories:
            # Modifier describes color/style/tone ("darker color", "more formal") without naming a garment
            preserve_category = True
            target_categories = [anchor_category]
        elif any(re.search(rf"\b{re.escape(cue)}\b", clean) for cue in PRESERVE_CUES):
            preserve_category = anchor_category in target_categories

    return ParsedIntent(
        preserve_category=preserve_category,
        inferred_anchor_category=anchor_category,
        target_categories=target_categories,
        target_colors=target_colors,
        target_styles=target_styles,
        tone_shift=tone_shift,
    )
