"""Evaluate OpenCLIP image-only vs. multimodal fusion vs. metadata re-ranking.

Ground-truth target sets are derived strictly from dataset taxonomy labels
(category, color, tone, style) without using the query parser, preventing
circular evaluation leakage.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.encoder import ClipEncoder
from app.index_store import FaissIndexStore
from app.schemas import ProductItem
from app.search_service import SearchService


def _build_queries(items: list[ProductItem], max_queries: int = 60) -> list[dict[str, Any]]:
    """Construct realistic multimodal queries from ground-truth dataset labels."""
    by_cat: dict[str, list[ProductItem]] = defaultdict(list)
    for item in items:
        by_cat[item.category].append(item)

    style_queries: list[dict[str, Any]] = []
    tone_queries: list[dict[str, Any]] = []
    joint_queries: list[dict[str, Any]] = []

    # 1. Style shift queries (preserve garment category, change style)
    style_prompts = {
        ("casual", "formal"): "same {cat} but formal",
        ("formal", "casual"): "relaxed weekend {cat} style",
        ("casual", "sports"): "athletic sports {cat} version",
    }
    for cat, cat_items in sorted(by_cat.items()):
        for (src_style, dst_style), template in style_prompts.items():
            anchors = [i for i in cat_items if i.style == src_style]
            targets = [i.id for i in cat_items if i.style == dst_style]
            if not anchors or len(targets) < 2:
                continue
            for anchor in anchors[:2]:
                target_ids = [tid for tid in targets if tid != anchor.id]
                if len(target_ids) < 2:
                    continue
                style_queries.append(
                    {
                        "id": f"q_style_{len(style_queries)+1:03d}",
                        "type": "style_shift",
                        "anchor_id": anchor.id,
                        "anchor_category": anchor.category,
                        "text": template.format(cat=cat),
                        "relevant_ids": target_ids,
                    }
                )

    # 2. Tone shift queries (preserve category via zero-shot/anchor, shift brightness)
    tone_templates = {
        ("light", "dark"): ["darker color", "deep dark shade"],
        ("neutral", "dark"): ["darker color", "dark tone"],
        ("dark", "light"): ["lighter shade", "bright clean color"],
    }
    for cat, cat_items in sorted(by_cat.items()):
        for (src_tone, dst_tone), phrases in tone_templates.items():
            anchors = [i for i in cat_items if i.tone == src_tone]
            targets = [i.id for i in cat_items if i.tone == dst_tone]
            if not anchors or len(targets) < 2:
                continue
            for idx, anchor in enumerate(anchors[:2]):
                target_ids = [tid for tid in targets if tid != anchor.id]
                if len(target_ids) < 2:
                    continue
                tone_queries.append(
                    {
                        "id": f"q_tone_{len(tone_queries)+1:03d}",
                        "type": "tone_shift",
                        "anchor_id": anchor.id,
                        "anchor_category": anchor.category,
                        "text": phrases[idx % len(phrases)],
                        "relevant_ids": target_ids,
                    }
                )

    # 3. Color + Style joint refinements
    for cat, cat_items in sorted(by_cat.items()):
        for target_color in ("black", "navy", "white", "blue"):
            for target_style in ("formal", "casual"):
                targets = [
                    i.id
                    for i in cat_items
                    if i.color == target_color and i.style == target_style
                ]
                if len(targets) < 2:
                    continue
                anchors = [
                    i
                    for i in cat_items
                    if i.color != target_color or i.style != target_style
                ]
                if not anchors:
                    continue
                anchor = anchors[0]
                target_ids = [tid for tid in targets if tid != anchor.id]
                if len(target_ids) < 2:
                    continue
                joint_queries.append(
                    {
                        "id": f"q_joint_{len(joint_queries)+1:03d}",
                        "type": "joint_refinement",
                        "anchor_id": anchor.id,
                        "anchor_category": anchor.category,
                        "text": f"{target_color} {target_style} {cat}",
                        "relevant_ids": target_ids,
                    }
                )

    # Interleave across all 3 query families so evaluation stays balanced up to max_queries
    queries: list[dict[str, Any]] = []
    buckets = [style_queries, tone_queries, joint_queries]
    pos = 0
    while len(queries) < max_queries and any(pos < len(b) for b in buckets):
        for bucket in buckets:
            if pos < len(bucket) and len(queries) < max_queries:
                queries.append(bucket[pos])
        pos += 1
    return queries


def _score_rankings(ranked_ids: list[str], relevant: set[str], k: int) -> tuple[float, float]:
    top_k = ranked_ids[:k]
    hits = sum(1 for rid in top_k if rid in relevant)
    recall = hits / len(relevant) if relevant else 0.0
    hit_flag = 1.0 if hits > 0 else 0.0
    return recall, hit_flag


def _reciprocal_rank(ranked_ids: list[str], relevant: set[str], k: int = 10) -> float:
    for rank, rid in enumerate(ranked_ids[:k], start=1):
        if rid in relevant:
            return 1.0 / rank
    return 0.0


def run_benchmark(
    data_dir: Path,
    out_path: Path,
    fusion_weight: float = 0.35,
    max_queries: int = 60,
) -> dict[str, Any]:
    cfg = get_settings()
    store = FaissIndexStore(embedding_dim=cfg.embedding_dim)
    if not store.load(data_dir / "index"):
        raise RuntimeError(
            f"FAISS index not found in {data_dir / 'index'}. Run build_index.py first."
        )

    encoder = ClipEncoder(
        model_name=cfg.openclip_model,
        pretrained=cfg.openclip_pretrained,
    )
    encoder._ensure_loaded()
    service = SearchService(encoder=encoder, index_store=store, rerank_weight=cfg.rerank_weight)

    queries = _build_queries(store.items, max_queries=max_queries)
    if not queries:
        raise RuntimeError("No evaluation queries could be constructed from catalog.")

    # Warm up text/image path once before timing
    service.search(reference_item_id=queries[0]["anchor_id"], text="black jacket", top_k=10)

    modes = [
        ("image_only", False, False),
        ("multimodal_fusion", True, False),
        ("multimodal_reranked", True, True),
    ]

    summary: dict[str, Any] = {}
    by_type: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for mode_name, use_text, use_rerank in modes:
        r5_list: list[float] = []
        r10_list: list[float] = []
        h5_list: list[float] = []
        h10_list: list[float] = []
        mrr10_list: list[float] = []
        latencies: list[float] = []

        for q in queries:
            t0 = time.perf_counter()
            resp = service.search(
                reference_item_id=q["anchor_id"],
                text=q["text"] if use_text else None,
                fusion_weight=fusion_weight if use_text else 0.0,
                rerank=use_rerank,
                top_k=10,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            ranked_ids = [r.id for r in resp.results]
            rel_set = set(q["relevant_ids"])
            r5, h5 = _score_rankings(ranked_ids, rel_set, 5)
            r10, h10 = _score_rankings(ranked_ids, rel_set, 10)
            mrr = _reciprocal_rank(ranked_ids, rel_set, 10)

            r5_list.append(r5)
            r10_list.append(r10)
            h5_list.append(h5)
            h10_list.append(h10)
            mrr10_list.append(mrr)

            by_type[mode_name][f"{q['type']}_r10"].append(r10)

        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        summary[mode_name] = {
            "recall_at_5": round(statistics.mean(r5_list), 4),
            "recall_at_10": round(statistics.mean(r10_list), 4),
            "hit_at_5": round(statistics.mean(h5_list), 4),
            "hit_at_10": round(statistics.mean(h10_list), 4),
            "mrr_at_10": round(statistics.mean(mrr10_list), 4),
            "p50_latency_ms": round(statistics.median(sorted_lat), 2),
            "p95_latency_ms": round(sorted_lat[p95_idx], 2),
        }

    breakdown = {
        mode_name: {k: round(statistics.mean(v), 4) for k, v in metrics.items()}
        for mode_name, metrics in by_type.items()
    }

    payload = {
        "config": {
            "model": cfg.openclip_model,
            "pretrained": cfg.openclip_pretrained,
            "device": encoder.device,
            "catalog_size": store.total_items,
            "num_queries": len(queries),
            "fusion_weight": fusion_weight,
            "rerank_weight": cfg.rerank_weight,
            "avg_relevant_per_query": round(
                statistics.mean(len(q["relevant_ids"]) for q in queries), 2
            ),
        },
        "metrics": summary,
        "breakdown_by_query_type": breakdown,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal retrieval benchmark.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "eval" / "results.json")
    parser.add_argument("--fusion-weight", type=float, default=0.35)
    parser.add_argument("--max-queries", type=int, default=60)
    args = parser.parse_args()

    res = run_benchmark(
        data_dir=args.data_dir,
        out_path=args.out,
        fusion_weight=args.fusion_weight,
        max_queries=args.max_queries,
    )
    print(json.dumps(res["metrics"], indent=2))
    print(f"[benchmark] Saved results to {args.out}")


if __name__ == "__main__":
    main()
