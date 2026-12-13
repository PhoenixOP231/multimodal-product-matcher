import type { CatalogResponse, HealthResponse, SearchResponse } from "./types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"
).replace(/\/$/, "");

export function resolveImageUrl(path: string): string {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://") || path.startsWith("blob:")) {
    return path;
  }
  return `${API_BASE_URL}${path.startsWith("/") ? path : `/${path}`}`;
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string };
    if (data?.detail) return data.detail;
  } catch {
    // Fallback to HTTP status text
  }
  return `Request failed (${res.status} ${res.statusText})`;
}

export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, {
    method: "GET",
    cache: "no-store",
    signal,
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as HealthResponse;
}

export async function getCatalog(params: {
  limit?: number;
  offset?: number;
  category?: string;
  color?: string;
  style?: string;
  signal?: AbortSignal;
}): Promise<CatalogResponse> {
  const qs = new URLSearchParams();
  if (params.limit !== undefined) qs.set("limit", String(params.limit));
  if (params.offset !== undefined) qs.set("offset", String(params.offset));
  if (params.category) qs.set("category", params.category);
  if (params.color) qs.set("color", params.color);
  if (params.style) qs.set("style", params.style);

  const res = await fetch(`${API_BASE_URL}/api/catalog?${qs.toString()}`, {
    method: "GET",
    cache: "no-store",
    signal: params.signal,
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as CatalogResponse;
}

export async function searchProducts(params: {
  imageFile?: File | null;
  referenceItemId?: string | null;
  text?: string;
  fusionWeight: number;
  rerank: boolean;
  topK?: number;
  categoryFilter?: string | null;
  signal?: AbortSignal;
}): Promise<SearchResponse> {
  const form = new FormData();
  if (params.imageFile) {
    form.append("image", params.imageFile);
  }
  if (params.referenceItemId) {
    form.append("reference_item_id", params.referenceItemId);
  }
  if (params.text?.trim()) {
    form.append("text", params.text.trim());
  }
  form.append("fusion_weight", params.fusionWeight.toFixed(2));
  form.append("rerank", String(params.rerank));
  form.append("top_k", String(params.topK ?? 12));
  if (params.categoryFilter) {
    form.append("category_filter", params.categoryFilter);
  }

  const res = await fetch(`${API_BASE_URL}/api/search`, {
    method: "POST",
    body: form,
    signal: params.signal,
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return (await res.json()) as SearchResponse;
}
