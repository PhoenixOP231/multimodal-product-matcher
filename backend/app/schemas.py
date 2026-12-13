"""Pydantic models for API requests and responses."""

from typing import Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_name: str
    pretrained: str
    device: str
    index_ready: bool
    total_items: int
    embedding_dim: int


class ProductItem(BaseModel):
    id: str
    title: str
    category: str
    color: str
    style: str
    tone: Literal["dark", "neutral", "light"] = "neutral"
    price: float
    image_url: str
    gender: str | None = None
    season: str | None = None
    source: str | None = None


class CatalogFacets(BaseModel):
    categories: list[str]
    colors: list[str]
    styles: list[str]


class CatalogResponse(BaseModel):
    total: int
    limit: int
    offset: int
    facets: CatalogFacets
    items: list[ProductItem]


class ParsedIntent(BaseModel):
    preserve_category: bool = False
    inferred_anchor_category: str | None = None
    target_categories: list[str] = Field(default_factory=list)
    target_colors: list[str] = Field(default_factory=list)
    target_styles: list[str] = Field(default_factory=list)
    tone_shift: Literal["darker", "lighter"] | None = None


class SearchQueryMeta(BaseModel):
    mode: Literal["image", "text", "multimodal"]
    text: str | None = None
    reference_item_id: str | None = None
    fusion_weight: float
    rerank: bool
    latency_ms: float
    parsed_intent: ParsedIntent


class SearchResultItem(BaseModel):
    id: str
    title: str
    category: str
    color: str
    style: str
    tone: Literal["dark", "neutral", "light"] = "neutral"
    price: float
    image_url: str
    clip_score: float
    attribute_score: float
    final_score: float
    baseline_rank: int
    final_rank: int
    rank_delta: int
    matched_attributes: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: SearchQueryMeta
    results: list[SearchResultItem]
