export interface HealthResponse {
  status: "ok" | "degraded";
  model_name: string;
  pretrained: string;
  device: string;
  index_ready: boolean;
  total_items: number;
  embedding_dim: number;
}

export interface ProductItem {
  id: string;
  title: string;
  category: string;
  color: string;
  style: string;
  tone: "dark" | "neutral" | "light";
  price: number;
  image_url: string;
  gender?: string | null;
  season?: string | null;
  source?: string | null;
}

export interface CatalogFacets {
  categories: string[];
  colors: string[];
  styles: string[];
}

export interface CatalogResponse {
  total: number;
  limit: number;
  offset: number;
  facets: CatalogFacets;
  items: ProductItem[];
}

export interface ParsedIntent {
  preserve_category: boolean;
  inferred_anchor_category: string | null;
  target_categories: string[];
  target_colors: string[];
  target_styles: string[];
  tone_shift: "darker" | "lighter" | null;
}

export interface SearchQueryMeta {
  mode: "image" | "text" | "multimodal";
  text: string | null;
  reference_item_id: string | null;
  fusion_weight: number;
  rerank: boolean;
  latency_ms: number;
  parsed_intent: ParsedIntent;
}

export interface SearchResultItem {
  id: string;
  title: string;
  category: string;
  color: string;
  style: string;
  tone: "dark" | "neutral" | "light";
  price: number;
  image_url: string;
  clip_score: number;
  attribute_score: number;
  final_score: number;
  baseline_rank: number;
  final_rank: number;
  rank_delta: number;
  matched_attributes: string[];
}

export interface SearchResponse {
  query: SearchQueryMeta;
  results: SearchResultItem[];
}
