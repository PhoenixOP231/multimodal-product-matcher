"""FastAPI entrypoint for the Multimodal Product/Outfit Matcher API."""

from __future__ import annotations

from contextlib import asynccontextmanager
import io
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.config import Settings, get_settings
from app.encoder import ClipEncoder
from app.index_store import FaissIndexStore
from app.schemas import CatalogFacets, CatalogResponse, HealthResponse, SearchResponse
from app.search_service import SearchService

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}


def create_app(
    settings: Settings | None = None,
    search_service: SearchService | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if search_service is not None:
            app_instance.state.search_service = search_service
        else:
            store = FaissIndexStore(embedding_dim=cfg.embedding_dim)
            if cfg.index_dir.exists():
                store.load(cfg.index_dir)
            encoder = ClipEncoder(
                model_name=cfg.openclip_model,
                pretrained=cfg.openclip_pretrained,
            )
            # Warm OpenCLIP weights only when index is present so health/cold starts stay explicit
            if store.is_ready:
                encoder._ensure_loaded()
            app_instance.state.search_service = SearchService(
                encoder=encoder,
                index_store=store,
                rerank_weight=cfg.rerank_weight,
            )
        yield

    application = FastAPI(
        title="Visual & Multimodal Product/Outfit Matcher API",
        version="1.0.0",
        description="OpenCLIP ViT-B-32 + FAISS IndexFlatIP retrieval with weighted query fusion and pairwise metadata re-ranking.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if not cfg.images_dir.exists():
        try:
            cfg.images_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    if cfg.images_dir.exists():
        application.mount("/images", StaticFiles(directory=str(cfg.images_dir)), name="images")

    def _service(request: Request) -> SearchService:
        return request.app.state.search_service

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        svc = _service(request)
        ready = svc.index_store.is_ready
        return HealthResponse(
            status="ok" if ready else "degraded",
            model_name=svc.encoder.model_name,
            pretrained=svc.encoder.pretrained,
            device=svc.encoder.device,
            index_ready=ready,
            total_items=svc.index_store.total_items,
            embedding_dim=svc.index_store.embedding_dim,
        )

    @application.get("/api/catalog", response_model=CatalogResponse)
    def get_catalog(
        request: Request,
        limit: int = Query(default=24, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        category: str | None = Query(default=None),
        color: str | None = Query(default=None),
        style: str | None = Query(default=None),
    ) -> CatalogResponse:
        svc = _service(request)
        items = svc.index_store.items
        if not items:
            return CatalogResponse(
                total=0,
                limit=limit,
                offset=offset,
                facets=CatalogFacets(categories=[], colors=[], styles=[]),
                items=[],
            )

        filtered = items
        if category:
            cat_l = category.strip().lower()
            filtered = [i for i in filtered if i.category.lower() == cat_l]
        if color:
            col_l = color.strip().lower()
            filtered = [i for i in filtered if i.color.lower() == col_l]
        if style:
            sty_l = style.strip().lower()
            filtered = [i for i in filtered if i.style.lower() == sty_l]

        return CatalogResponse(
            total=len(filtered),
            limit=limit,
            offset=offset,
            facets=svc.index_store.facets(),
            items=filtered[offset : offset + limit],
        )

    @application.post("/api/search", response_model=SearchResponse)
    async def search_products(
        request: Request,
        image: UploadFile | None = File(default=None),
        reference_item_id: str | None = Form(default=None),
        text: str | None = Form(default=None),
        fusion_weight: float = Form(default=cfg.default_fusion_weight, ge=0.0, le=1.0),
        rerank: bool = Form(default=True),
        top_k: int = Form(default=12, ge=1, le=50),
        category_filter: str | None = Form(default=None),
    ) -> SearchResponse:
        svc = _service(request)
        if not svc.index_store.is_ready:
            raise HTTPException(
                status_code=503,
                detail="FAISS index is not ready. Run scripts/seed_dataset.py and scripts/build_index.py.",
            )

        clean_ref = reference_item_id.strip() if reference_item_id else None
        clean_text = text.strip() if text else None
        if image is None and not clean_ref and not clean_text:
            raise HTTPException(
                status_code=422,
                detail="Provide at least one of: uploaded image, reference_item_id, or text query.",
            )

        pil_image: Image.Image | None = None
        if image is not None:
            if image.content_type and image.content_type.lower() not in ALLOWED_IMAGE_TYPES:
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported image media type: {image.content_type}",
                )
            raw = await image.read()
            if not raw:
                raise HTTPException(status_code=422, detail="Uploaded image file is empty.")
            if len(raw) > cfg.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image exceeds max upload size ({cfg.max_upload_bytes // (1024 * 1024)} MB).",
                )
            try:
                pil_image = Image.open(io.BytesIO(raw)).convert("RGB")
            except UnidentifiedImageError as exc:
                raise HTTPException(status_code=422, detail="Invalid or corrupted image file.") from exc

        try:
            return svc.search(
                image=pil_image,
                reference_item_id=clean_ref,
                text=clean_text,
                fusion_weight=fusion_weight,
                rerank=rerank,
                top_k=top_k,
                category_filter=category_filter,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return application


app = create_app()
