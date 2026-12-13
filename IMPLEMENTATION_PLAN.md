# Implementation Plan: Visual & Multimodal Product/Outfit Matcher

## 1. System Architecture Overview

A full-stack multimodal product and outfit discovery engine built on OpenCLIP (`ViT-B-32`), FAISS (`IndexFlatIP`), and a metadata-aware pairwise re-ranking layer, served via FastAPI and a Next.js + Tailwind CSS atelier-grade interface.

```
[Reference Photo + Text Modifier + Fusion Weight (alpha)]
                        │
                        ▼
       OpenCLIP ViT-B-32 (laion2b_s34b_b79k)
          ├─ Image Encoder ──► L2-norm v_img (512-d)
          └─ Text Encoder  ──► L2-norm v_txt (512-d)
                        │
                        ▼
   Weighted Vector Arithmetic:
   q = normalize((1 - alpha) * v_img + alpha * v_txt)
                        │
                        ▼
      FAISS IndexFlatIP (Top-4K Candidate Pool)
                        │
                        ▼
   Pairwise Metadata Re-Ranker (category, color, style)
                        │
                        ▼
      Ranked Products + Similarity & Boost Telemetry
```

---

## 2. Monorepo Folder Structure

```text
multimodal-product-matcher/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Backend pytest + Frontend lint/typecheck/build CI
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py               # Pydantic settings (paths, model tag, default weights, CORS)
│   │   ├── main.py                 # FastAPI app, lifespan model/index loader, static /images mount
│   │   ├── schemas.py              # Pydantic request/response models & health/search contracts
│   │   ├── encoder.py              # OpenCLIP ViT-B-32 wrapper (image/text L2-normalized embeddings)
│   │   ├── index_store.py          # FAISS IndexFlatIP persistence, search, and metadata lookup
│   │   ├── query_parser.py         # Deterministic modifier intent extraction (category/color/style/tone)
│   │   ├── reranker.py             # Lightweight pairwise metadata re-ranking & score attribution
│   │   └── search_service.py       # Orchestrates encoding, weighted fusion, FAISS query, and re-ranking
│   ├── tests/
│   │   ├── conftest.py             # Shared synthetic embedding & fixture helpers (offline-safe)
│   │   ├── test_fusion_and_parser.py
│   │   ├── test_index_and_reranker.py
│   │   └── test_api.py             # FastAPI TestClient contract tests (/health, /api/catalog, /api/search)
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── globals.css         # Tailwind v4 tokens & design system variables
│   │   │   ├── layout.tsx          # Font loading (editorial display + mono) & shell metadata
│   │   │   └── page.tsx            # Multimodal studio workspace
│   │   ├── components/
│   │   │   ├── ui/                 # shadcn/ui primitives (button, slider, badge, card, switch, input)
│   │   │   ├── floating-nav.tsx    # Floating island header with backend health/index telemetry
│   │   │   ├── query-composer.tsx  # Drag-and-drop image upload, quick-pick looks, modifier & alpha slider
│   │   │   └── results-grid.tsx    # Double-bezel product cards with similarity & rank-delta badges
│   │   └── lib/
│   │       ├── api.ts              # Typed FastAPI client
│   │       ├── types.ts            # Shared TypeScript API contracts
│   │       └── utils.ts            # cn() helper
│   ├── .env.example
│   ├── components.json             # shadcn/ui configuration
│   ├── next.config.ts
│   ├── package.json
│   └── tsconfig.json
├── scripts/
│   ├── seed_dataset.py             # Downloads 300-400 open-license fashion items (+ offline synthetic fallback)
│   └── build_index.py              # Encodes catalog images via OpenCLIP ViT-B-32 and writes FAISS IndexFlatIP
├── eval/
│   ├── benchmark.py                # Computes Recall@5, Recall@10, MRR@10 across 3 retrieval modes
│   └── results.json                # Generated benchmark output consumed in README
├── data/                           # Local runtime data (images/ & index/ gitignored; metadata schema documented)
│   └── .gitkeep
├── .gitignore
├── IMPLEMENTATION_PLAN.md
├── LICENSE                         # MIT License
└── README.md
```

---

## 3. API Contract (`backend/app`)

Base URL (local dev): `http://localhost:8000`

### `GET /health`
Returns service readiness, active model configuration, and FAISS index statistics.

```json
{
  "status": "ok",
  "model_name": "ViT-B-32",
  "pretrained": "laion2b_s34b_b79k",
  "device": "cuda",
  "index_ready": true,
  "total_items": 360,
  "embedding_dim": 512
}
```

### `GET /api/catalog`
Returns paginated catalog items for browsing and one-click reference selection.
- Query params: `limit` (int, default `24`, max `100`), `offset` (int, default `0`), `category` (optional str), `color` (optional str), `style` (optional str).

```json
{
  "total": 360,
  "limit": 24,
  "offset": 0,
  "facets": {
    "categories": ["jacket", "shirt", "trousers", "dress", "sneakers", "coat"],
    "colors": ["black", "navy", "white", "beige", "olive", "burgundy"],
    "styles": ["formal", "casual", "streetwear", "minimalist", "athletic"]
  },
  "items": [
    {
      "id": "item_0001",
      "title": "Charcoal Structured Wool Blazer",
      "category": "jacket",
      "color": "charcoal",
      "style": "formal",
      "tone": "dark",
      "price": 185.0,
      "image_url": "/images/item_0001.jpg"
    }
  ]
}
```

### `POST /api/search` (`multipart/form-data`)
Executes visual, text-only, or multimodal fused retrieval with optional pairwise metadata re-ranking.
- Form fields:
  - `image` (optional `UploadFile`): JPEG/PNG/WebP reference photo (max 10 MB).
  - `reference_item_id` (optional `string`): Existing catalog ID used as visual query when no file is uploaded.
  - `text` (optional `string`): Text modifier (e.g., `"same jacket but formal"`, `"darker color"`).
  - `fusion_weight` (`float`, default `0.35`, range `0.0..1.0`): Weight $\alpha$ assigned to text embedding when both image and text are supplied; `0.0` is pure visual, `1.0` is pure text.
  - `rerank` (`bool`, default `true`): Enables pairwise metadata re-ranking layer.
  - `top_k` (`int`, default `12`, range `1..50`): Number of ranked results to return.
  - `category_filter` (optional `string`): Optional hard category filter.
- Validation: Returns `422` if neither `image`, `reference_item_id`, nor non-empty `text` is provided; `415` for unsupported image MIME types; `404` if `reference_item_id` does not exist; `503` if FAISS index is not built.

```json
{
  "query": {
    "mode": "multimodal",
    "text": "same jacket but formal",
    "fusion_weight": 0.35,
    "rerank": true,
    "latency_ms": 28.4,
    "parsed_intent": {
      "preserve_category": true,
      "target_categories": ["jacket"],
      "target_colors": [],
      "target_styles": ["formal"],
      "tone_shift": null
    }
  },
  "results": [
    {
      "id": "item_0042",
      "title": "Midnight Tailored Single-Breasted Blazer",
      "category": "jacket",
      "color": "navy",
      "style": "formal",
      "tone": "dark",
      "price": 210.0,
      "image_url": "/images/item_0042.jpg",
      "clip_score": 0.3412,
      "attribute_score": 0.85,
      "final_score": 0.443,
      "baseline_rank": 6,
      "final_rank": 1,
      "rank_delta": 5,
      "matched_attributes": ["category:jacket", "style:formal"]
    }
  ]
}
```

### `GET /images/{filename}`
Static file mount serving catalog product images cleanly from `data/images/`.

---

## 4. Core Algorithms & Technical Design

### 4.1 OpenCLIP Embedding & FAISS `IndexFlatIP`
- Model: `ViT-B-32` (`laion2b_s34b_b79k`), evaluated in `torch.no_grad()` + `model.eval()`.
- All image and text vectors are L2-normalized ($\hat{v} = v / \|v\|_2$) so inner product in `faiss.IndexFlatIP(512)` equals exact cosine similarity.
- `scripts/build_index.py` batch-encodes `data/catalog.json` images, writes `data/index/products.faiss`, `data/index/embeddings.npy`, and `data/index/metadata.json`.

### 4.2 Multimodal Query Fusion
- Image-only (`text` empty): $q = \hat{v}_{\text{img}}$
- Text-only (`image` omitted): $q = \hat{v}_{\text{txt}}$
- Multimodal (`image` + `text`):
  $$q = \frac{(1 - \alpha)\,\hat{v}_{\text{img}} + \alpha\,\hat{v}_{\text{txt}}}{\|(1 - \alpha)\,\hat{v}_{\text{img}} + \alpha\,\hat{v}_{\text{txt}}\|_2}$$

### 4.3 Lightweight Pairwise Re-Ranking Layer
1. Retrieve candidate pool $C$ of size $\min(N, \max(4 \cdot \text{top\_k}, 48))$ from `IndexFlatIP`.
2. Infer query metadata intent from `text` (and reference item's category when phrases like `"same"`, `"similar"`, or tone modifiers like `"darker color"` imply category preservation).
3. Compute attribute alignment $s_{\text{attr}}(q, c) \in [-1, 1]$ across `(category, color/tone, style)` plus pairwise relative adjustments across top candidates (boosting candidates that satisfy modified attributes while preserving anchor category over unaligned high-norm CLIP outliers).
4. Final score: $s_{\text{final}} = (1 - \beta)\,s_{\text{clip}} + \beta\,s_{\text{attr}}$ (default $\beta = 0.22$), preserving `baseline_rank` and `rank_delta` for full observability.

### 4.4 Bootstrap Dataset (`scripts/seed_dataset.py`)
- Primary source: Downloads 300–400 open-license fashion product samples + clean metadata (e.g., `ashraq/fashion-product-images-small` via HuggingFace Hub datasets parquet/API, using `huggingface_hub` + `Pillow` + `pyarrow`/`requests` or lightweight HTTP fetch).
- Offline/CI deterministic fallback (`--synthetic` or automatic fallback if network unavailable): Generates crisp 256x256 studio-lit garment product images with distinct silhouettes, textures, and colorways paired with structured metadata (`category`, `color`, `tone`, `style`, `title`, `price`).

### 4.5 Evaluation Suite (`eval/benchmark.py`)
- Builds a reproducible multi-category benchmark of multimodal modifier queries (style transforms like `"same jacket but formal"`, color/tone shifts like `"darker color"`, `"in olive"`, and cross-attribute refinements) with explicit ground-truth target sets derived from held-out catalog pairs.
- Reports `Recall@5`, `Recall@10`, `MRR@10`, and query latency across:
  1. Image-only baseline
  2. Multimodal vector fusion (`alpha = 0.35`, no re-ranking)
  3. Multimodal vector fusion + pairwise metadata re-ranking
- Outputs structured metrics to `eval/results.json`.

---

## 5. Dependencies

### Backend (`backend/requirements.txt`)
Target runtime: Python 3.12 / 3.13
- `fastapi>=0.115.0,<1.0.0`
- `uvicorn[standard]>=0.32.0,<1.0.0`
- `python-multipart>=0.0.12`
- `pydantic>=2.9.0,<3.0.0`
- `pydantic-settings>=2.6.0,<3.0.0`
- `numpy>=1.26.0,<3.0.0`
- `pillow>=10.4.0`
- `torch>=2.5.0`
- `open-clip-torch>=2.26.0`
- `faiss-cpu>=1.9.0`
- `requests>=2.32.0`
- `pytest>=8.3.0`
- `httpx>=0.27.0`

*(If downloading HF Parquet directly in `seed_dataset.py`, uses standard `requests` / `huggingface_hub` already installed with `open-clip-torch`, or optional `pyarrow` / `datasets` — kept minimal per Ponytail rule.)*

### Frontend (`frontend/package.json`)
Target runtime: Node.js 22+ / 24+
- `next`: `^16.0.0` (App Router, TypeScript)
- `react` & `react-dom`: `^19.0.0`
- `tailwindcss`: `^4.0.0` & `@tailwindcss/postcss`
- `lucide-react`: icons
- `motion`: spring physics & layout transitions (`motion/react`)
- `gsap` + `@gsap/react`: scroll & reveal choreography
- `clsx` + `tailwind-merge` + `class-variance-authority`: `shadcn/ui` styling primitives
- DevDependencies: `typescript`, `@types/node`, `@types/react`, `@types/react-dom`, `eslint`, `eslint-config-next`

---

## 6. Execution Phases & Verification Gates

1. **Phase 1 (Current)**: Review and approve `IMPLEMENTATION_PLAN.md`.
2. **Phase 2 (Backend & Tests)**:
   - Implement `backend/app/*`, `scripts/seed_dataset.py`, `scripts/build_index.py`, and `backend/tests/*`.
   - Create isolated `backend/.venv`, install dependencies, seed dataset, build FAISS index, and pass all `pytest` tests.
3. **Phase 3 (Frontend & E2E)**:
   - Scaffold Next.js + Tailwind v4 + `shadcn/ui` frontend adhering to editorial fashion/atelier craft (`Instrument Serif` + `Plus Jakarta Sans` + `JetBrains Mono`, floating island navbar, double-bezel cards, drag-and-drop upload, fusion weight slider, score badges).
   - Verify `npm run build` and end-to-end search against live FastAPI server on `localhost:8000` (inspect rendered UI in browser).
4. **Phase 4 (Benchmark, CI & Portfolio Docs)**:
   - Run `eval/benchmark.py` to generate `eval/results.json`.
   - Create `.github/workflows/ci.yml`, `LICENSE` (MIT), and portfolio-grade `README.md` with Mermaid architecture diagram, benchmark results table, failure modes, and setup instructions.
5. **Phase 5 (Security Audit & GitHub Publish)**:
   - Verify `.gitignore` excludes virtualenvs, `node_modules/`, `.next/`, `data/images/`, `data/index/`, FAISS caches, and model weights.
   - Audit codebase for secrets, hardcoded absolute paths, and oversized files.
   - Check `gh auth status`, initialize Git with clean conventional commits, create public repo `PhoenixOP231/multimodal-product-matcher` with topics (`computer-vision`, `clip`, `faiss`, `fastapi`, `nextjs`, `multimodal-ai`), push to `main`, and return the live URL.
