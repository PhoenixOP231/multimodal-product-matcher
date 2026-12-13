"""Shared dataset seeding and FAISS index construction utilities."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import random
import socket
from typing import Any

from PIL import Image, ImageDraw
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import connection as urllib3_connection
from urllib3.util.retry import Retry

from app.encoder import ClipEncoder
from app.index_store import FaissIndexStore
from app.schemas import ProductItem

HF_METADATA_DATASET = "ashraq/fashion-product-images-small"
HF_HIRES_DATASET = "ceyda/fashion-products-small"
DATASETS_FILTER_URL = "https://datasets-server.huggingface.co/filter"

STRATIFIED_QUERIES: list[tuple[str, int]] = [
    ('"articleType"=\'Jackets\'', 35),
    ('"articleType"=\'Blazers\'', 20),
    ('"articleType"=\'Shirts\' AND "usage"=\'Formal\'', 35),
    ('"articleType"=\'Shirts\' AND "usage"=\'Casual\'', 35),
    ('"articleType"=\'Tshirts\'', 40),
    ('"articleType"=\'Trousers\'', 35),
    ('"articleType"=\'Jeans\'', 30),
    ('"articleType"=\'Dresses\'', 35),
    ('"articleType"=\'Formal Shoes\'', 30),
    ('"articleType"=\'Casual Shoes\'', 30),
    ('"articleType"=\'Sports Shoes\'', 25),
    ('"articleType"=\'Handbags\'', 25),
    ('"articleType"=\'Watches\'', 25),
]

CATEGORY_MAP: dict[str, str] = {
    "jackets": "jacket",
    "blazers": "jacket",
    "shirts": "shirt",
    "tshirts": "tshirt",
    "tops": "tshirt",
    "trousers": "trousers",
    "jeans": "jeans",
    "dresses": "dress",
    "kurtas": "kurta",
    "formal shoes": "shoes",
    "casual shoes": "shoes",
    "sports shoes": "shoes",
    "heels": "shoes",
    "flats": "shoes",
    "sandals": "shoes",
    "handbags": "handbag",
    "watches": "watch",
    "sweaters": "sweater",
    "sweatshirts": "sweater",
}

COLOR_TONE_MAP: dict[str, tuple[str, str]] = {
    "black": ("black", "dark"),
    "charcoal": ("grey", "dark"),
    "navy blue": ("navy", "dark"),
    "blue": ("blue", "neutral"),
    "teal": ("blue", "neutral"),
    "turquoise blue": ("blue", "light"),
    "white": ("white", "light"),
    "off white": ("white", "light"),
    "cream": ("white", "light"),
    "grey": ("grey", "neutral"),
    "grey melange": ("grey", "neutral"),
    "silver": ("grey", "light"),
    "steel": ("grey", "neutral"),
    "brown": ("brown", "neutral"),
    "coffee brown": ("brown", "dark"),
    "tan": ("brown", "light"),
    "khaki": ("brown", "light"),
    "taupe": ("beige", "neutral"),
    "beige": ("beige", "light"),
    "nude": ("beige", "light"),
    "red": ("red", "neutral"),
    "maroon": ("red", "dark"),
    "burgundy": ("red", "dark"),
    "rust": ("orange", "dark"),
    "green": ("green", "neutral"),
    "olive": ("green", "dark"),
    "pink": ("pink", "light"),
    "peach": ("pink", "light"),
    "magenta": ("pink", "neutral"),
    "yellow": ("yellow", "light"),
    "mustard": ("yellow", "neutral"),
    "gold": ("yellow", "light"),
    "purple": ("purple", "dark"),
    "lavender": ("purple", "light"),
    "mauve": ("purple", "neutral"),
    "orange": ("orange", "neutral"),
}

STYLE_MAP: dict[str, str] = {
    "formal": "formal",
    "party": "formal",
    "casual": "casual",
    "smart casual": "casual",
    "sports": "sports",
    "ethnic": "ethnic",
}

PRICE_BANDS: dict[str, tuple[int, int]] = {
    "jacket": (125, 290),
    "shirt": (55, 130),
    "tshirt": (28, 68),
    "trousers": (75, 165),
    "jeans": (80, 155),
    "dress": (95, 240),
    "shoes": (85, 220),
    "handbag": (110, 320),
    "watch": (140, 390),
    "sweater": (70, 160),
    "kurta": (60, 145),
}

SYNTHETIC_PALETTE: dict[str, tuple[tuple[int, int, int], str]] = {
    "black": ((24, 24, 28), "dark"),
    "navy": ((26, 42, 78), "dark"),
    "grey": ((120, 124, 132), "neutral"),
    "white": ((236, 234, 228), "light"),
    "beige": ((212, 194, 168), "light"),
    "brown": ((112, 74, 48), "neutral"),
    "green": ((66, 88, 62), "dark"),
    "red": ((142, 38, 48), "dark"),
}


def _prefer_ipv4_if_ipv6_unreachable() -> None:
    """Avoid 20s dual-stack timeouts on networks with broken IPv6 routing."""
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.settimeout(1.5)
        sock.connect(("2606:4700:4700::1111", 443))
        sock.close()
    except OSError:
        urllib3_connection.allowed_gai_family = lambda: socket.AF_INET


def _http_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "multimodal-product-matcher/1.0"})
    retries = Retry(
        total=4,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _deterministic_price(item_id: str, category: str, style: str) -> float:
    lo, hi = PRICE_BANDS.get(category, (50, 150))
    digest = int(hashlib.sha1(item_id.encode("utf-8")).hexdigest()[:8], 16)
    base = lo + (digest % (hi - lo + 1))
    if style == "formal":
        base += 20
    return float(round(base / 5) * 5)


def _normalize_row(row: dict[str, Any]) -> dict[str, Any] | None:
    raw_cat = str(row.get("articleType") or "").strip().lower()
    category = CATEGORY_MAP.get(raw_cat)
    if not category:
        return None

    raw_color = str(row.get("baseColour") or "").strip().lower()
    color, tone = COLOR_TONE_MAP.get(raw_color, ("grey", "neutral"))

    raw_usage = str(row.get("usage") or "Casual").strip().lower()
    style = STYLE_MAP.get(raw_usage, "casual")

    raw_id = str(row.get("id") or "").strip()
    if not raw_id:
        return None

    title = str(
        row.get("productDisplayName") or f"{color.title()} {style.title()} {category.title()}"
    ).strip()
    return {
        "raw_id": raw_id,
        "id": f"prod_{raw_id}",
        "title": title,
        "category": category,
        "color": color,
        "style": style,
        "tone": tone,
        "price": _deterministic_price(raw_id, category, style),
        "gender": str(row.get("gender") or "Unisex").strip(),
        "season": str(row.get("season") or "All-Season").strip(),
        "fallback_image_url": (row.get("image") or {}).get("src"),
        "source": f"hf:{HF_METADATA_DATASET}",
    }


def _fetch_hires_urls(session: requests.Session, raw_ids: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    batch_size = 25
    batches = [raw_ids[i : i + batch_size] for i in range(0, len(raw_ids), batch_size)]

    def _fetch_batch(batch: list[str]) -> dict[str, str]:
        where = " OR ".join(f"\"id\"='{rid}'" for rid in batch)
        resp = session.get(
            DATASETS_FILTER_URL,
            params={
                "dataset": HF_HIRES_DATASET,
                "config": "default",
                "split": "train",
                "where": where,
                "offset": 0,
                "length": len(batch),
            },
            timeout=25,
        )
        out: dict[str, str] = {}
        if resp.ok:
            for item in resp.json().get("rows", []):
                row = item.get("row", {})
                rid = str(row.get("id") or "")
                src = (row.get("image") or {}).get("src")
                if rid and src:
                    out[rid] = src
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_fetch_batch, b) for b in batches]
        for fut in as_completed(futures):
            try:
                mapping.update(fut.result())
            except Exception:
                continue
    return mapping


def seed_from_huggingface(data_dir: Path, limit: int = 360) -> list[dict[str, Any]]:
    """Download stratified real fashion product catalog + images from HuggingFace."""
    _prefer_ipv4_if_ipv6_unreachable()
    images_dir = data_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    session = _http_session()

    per_bucket_scale = max(0.35, min(1.0, limit / 360.0))
    candidates: dict[str, dict[str, Any]] = {}
    for where_clause, bucket_limit in STRATIFIED_QUERIES:
        if len(candidates) >= limit:
            break
        scaled_limit = max(8, int(round(bucket_limit * per_bucket_scale)))
        resp = session.get(
            DATASETS_FILTER_URL,
            params={
                "dataset": HF_METADATA_DATASET,
                "config": "default",
                "split": "train",
                "where": where_clause,
                "offset": 0,
                "length": min(100, scaled_limit * 2),
            },
            timeout=25,
        )
        resp.raise_for_status()
        added = 0
        for row_wrap in resp.json().get("rows", []):
            norm = _normalize_row(row_wrap.get("row", {}))
            if norm is None or norm["raw_id"] in candidates:
                continue
            candidates[norm["raw_id"]] = norm
            added += 1
            if added >= scaled_limit or len(candidates) >= limit:
                break

    selected = list(candidates.values())[:limit]
    if not selected:
        raise RuntimeError("No valid records fetched from HuggingFace datasets-server.")

    hires_urls = _fetch_hires_urls(session, [item["raw_id"] for item in selected])

    def _download_one(item: dict[str, Any]) -> dict[str, Any] | None:
        url = hires_urls.get(item["raw_id"]) or item["fallback_image_url"]
        if not url:
            return None
        resp = session.get(url, timeout=20)
        if not resp.ok or not resp.content:
            fb = item["fallback_image_url"]
            if fb and fb != url:
                resp = session.get(fb, timeout=20)
            if not resp.ok or not resp.content:
                return None

        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        if img.width < 120:
            img = img.resize((img.width * 3, img.height * 3), Image.Resampling.LANCZOS)
        filename = f"{item['id']}.jpg"
        img.save(images_dir / filename, format="JPEG", quality=88)

        return {
            "id": item["id"],
            "title": item["title"],
            "category": item["category"],
            "color": item["color"],
            "style": item["style"],
            "tone": item["tone"],
            "price": item["price"],
            "image_url": f"/images/{filename}",
            "gender": item["gender"],
            "season": item["season"],
            "source": (
                f"hf:{HF_HIRES_DATASET}" if item["raw_id"] in hires_urls else item["source"]
            ),
        }

    catalog: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_download_one, item) for item in selected]
        for fut in as_completed(futures):
            try:
                record = fut.result()
                if record is not None:
                    catalog.append(record)
            except Exception:
                continue

    catalog.sort(key=lambda r: r["id"])
    return catalog


def _draw_garment(
    draw: ImageDraw.ImageDraw, category: str, rgb: tuple[int, int, int], style: str
) -> None:
    shade = tuple(max(0, c - 26) for c in rgb)
    hi = tuple(min(255, c + 24) for c in rgb)
    if category in {"jacket", "shirt", "tshirt", "sweater"}:
        draw.polygon(
            [
                (72, 64), (184, 64), (212, 128), (186, 140), (174, 106),
                (174, 210), (82, 210), (82, 106), (70, 140), (44, 128),
            ],
            fill=rgb,
            outline=shade,
        )
        if style == "formal" or category == "jacket":
            draw.polygon([(104, 64), (128, 126), (152, 64)], fill=hi)
    elif category in {"trousers", "jeans"}:
        draw.polygon(
            [(82, 54), (174, 54), (182, 214), (138, 214), (128, 124), (118, 214), (74, 214)],
            fill=rgb,
            outline=shade,
        )
    elif category == "dress":
        draw.polygon(
            [(100, 52), (156, 52), (168, 118), (196, 216), (60, 216), (88, 118)],
            fill=rgb,
            outline=shade,
        )
    elif category == "shoes":
        draw.rounded_rectangle([54, 132, 204, 186], radius=22, fill=rgb, outline=shade, width=3)
        draw.rectangle([56, 174, 202, 192], fill=hi)
    elif category == "handbag":
        draw.arc([94, 52, 162, 116], start=180, end=360, fill=shade, width=8)
        draw.rounded_rectangle([64, 96, 192, 206], radius=16, fill=rgb, outline=shade, width=3)
    else:
        draw.rectangle([114, 46, 142, 210], fill=shade)
        draw.ellipse([86, 86, 170, 170], fill=rgb, outline=hi, width=5)


def seed_synthetic(data_dir: Path, limit: int = 240, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic offline Pillow product generator for unit tests and CI."""
    rng = random.Random(seed)
    images_dir = data_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        "jacket", "shirt", "tshirt", "trousers", "jeans", "dress", "shoes", "handbag", "watch"
    ]
    styles = ["formal", "casual", "sports"]
    colors = list(SYNTHETIC_PALETTE.keys())

    catalog: list[dict[str, Any]] = []
    idx = 0
    while len(catalog) < limit:
        cat = categories[idx % len(categories)]
        col = colors[(idx // len(categories) + idx) % len(colors)]
        sty = styles[(idx // 3) % len(styles)]
        rgb, tone = SYNTHETIC_PALETTE[col]
        idx += 1
        item_id = f"syn_{idx:04d}"

        bg_val = 245 if tone == "dark" else 232
        img = Image.new("RGB", (256, 256), (bg_val, bg_val - 2, bg_val - 6))
        draw = ImageDraw.Draw(img)
        _draw_garment(draw, cat, rgb, sty)

        filename = f"{item_id}.jpg"
        img.save(images_dir / filename, format="JPEG", quality=88)

        catalog.append(
            {
                "id": item_id,
                "title": f"{col.title()} {sty.title()} {cat.title()} #{idx}",
                "category": cat,
                "color": col,
                "style": sty,
                "tone": tone,
                "price": float(rng.choice([65, 85, 110, 145, 180, 220])),
                "image_url": f"/images/{filename}",
                "gender": "Unisex",
                "season": "All-Season",
                "source": "synthetic",
            }
        )
    return catalog


def build_faiss_index(
    data_dir: Path,
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
    device: str | None = None,
    batch_size: int = 32,
) -> tuple[int, int]:
    """Encode catalog images and save FAISS IndexFlatIP + metadata."""
    catalog_path = data_dir / "catalog.json"
    raw_items = json.loads(catalog_path.read_text(encoding="utf-8"))
    items = [ProductItem(**row) for row in raw_items]

    images: list[Image.Image] = []
    valid_items: list[ProductItem] = []
    for item in items:
        img_path = data_dir / "images" / Path(item.image_url).name
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            images.append(im.convert("RGB"))
        valid_items.append(item)

    encoder = ClipEncoder(model_name=model_name, pretrained=pretrained, device=device)
    embeddings = encoder.encode_images_batch(images, batch_size=batch_size)
    store = FaissIndexStore(embedding_dim=int(embeddings.shape[1]))
    store.build(valid_items, embeddings)
    store.save(data_dir / "index")
    return store.total_items, store.embedding_dim
