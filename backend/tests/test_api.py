"""FastAPI contract tests for /health, /api/catalog, and /api/search."""

from __future__ import annotations

import io
from pathlib import Path
import sys
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import Settings
from app.encoder import ClipEncoder
from app.index_store import FaissIndexStore
from app.main import create_app
from app.search_service import SearchService
from scripts.seed_dataset import seed_synthetic


def test_api_endpoints_with_populated_index(tmp_path: Path, populated_service: SearchService) -> None:
    settings = Settings(data_dir=tmp_path)
    app = create_app(settings=settings, search_service=populated_service)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["status"] == "ok"
        assert h_json["index_ready"] is True
        assert h_json["total_items"] == 6

        catalog = client.get("/api/catalog?category=jacket&limit=10")
        assert catalog.status_code == 200
        c_json = catalog.json()
        assert c_json["total"] == 3
        assert all(item["category"] == "jacket" for item in c_json["items"])

        # Multimodal reference_item_id search
        ref_search = client.post(
            "/api/search",
            data={
                "reference_item_id": "j_casual_beige",
                "text": "same jacket but formal",
                "fusion_weight": "0.35",
                "rerank": "true",
                "top_k": "3",
            },
        )
        assert ref_search.status_code == 200
        s_json = ref_search.json()
        assert s_json["query"]["mode"] == "multimodal"
        assert s_json["results"][0]["category"] == "jacket"
        assert s_json["results"][0]["style"] == "formal"
        assert all(r["id"] != "j_casual_beige" for r in s_json["results"])

        # Uploaded image + text modifier
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (30, 32, 38)).save(buf, format="JPEG")
        buf.seek(0)
        upload_search = client.post(
            "/api/search",
            files={"image": ("query.jpg", buf, "image/jpeg")},
            data={"text": "darker color", "fusion_weight": "0.4", "rerank": "true", "top_k": "3"},
        )
        assert upload_search.status_code == 200
        u_json = upload_search.json()
        assert u_json["query"]["parsed_intent"]["inferred_anchor_category"] == "jacket"
        assert u_json["results"][0]["tone"] == "dark"

        # Validation errors
        empty = client.post("/api/search", data={"fusion_weight": "0.35"})
        assert empty.status_code == 422

        bad_ref = client.post("/api/search", data={"reference_item_id": "nonexistent"})
        assert bad_ref.status_code == 404

        bad_mime = client.post(
            "/api/search",
            files={"image": ("bad.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        assert bad_mime.status_code == 415


def test_api_degraded_when_index_missing(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    empty_store = FaissIndexStore(embedding_dim=512)
    svc = SearchService(encoder=ClipEncoder(), index_store=empty_store)
    app = create_app(settings=settings, search_service=svc)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["index_ready"] is False

        search = client.post("/api/search", data={"text": "black jacket"})
        assert search.status_code == 503


def test_synthetic_seed_script_helper(tmp_path: Path) -> None:
    items = seed_synthetic(tmp_path, limit=18, seed=7)
    assert len(items) == 18
    assert (tmp_path / "images" / "syn_0001.jpg").exists()
