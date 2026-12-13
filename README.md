# Visual & Multimodal Product / Outfit Matcher

A production-grade multimodal fashion and product retrieval engine combining **OpenCLIP (`ViT-B-32`)** embeddings, **FAISS (`IndexFlatIP`)** exact cosine similarity search, weighted query vector arithmetic, zero-shot anchor category inference, and a lightweight pairwise metadata re-ranking layer—served through a **FastAPI** backend and **Next.js + Tailwind CSS** studio interface.

---

## System Architecture

```mermaid
flowchart LR
    UI["Next.js Studio UI (Drag & Drop + Modifier + Fusion Slider)"] -->|multipart/form-data| API["FastAPI /api/search"]
    API -->|"Image / Ref ID"| IMG["OpenCLIP Image Encoder (ViT-B-32)"]
    API -->|"Optional Modifier"| TXT["OpenCLIP Text Encoder (ViT-B-32)"]
    IMG -->|"L2-norm v_img (512-d)"| FUSE["Weighted Vector Fusion: normalize((1 - alpha) v_img + alpha v_txt)"]
    TXT -->|"L2-norm v_txt (512-d)"| FUSE
    IMG -->|"Zero-shot category prior"| PARSE["Query Intent Parser (category, color, style, tone)"]
    API -->|"Text cues"| PARSE
    FUSE -->|"Unit query vector"| FAISS["FAISS IndexFlatIP (Top-5K Candidate Pool)"]
    FAISS -->|"CLIP cosine scores"| RERANK["Pairwise Metadata Re-Ranker"]
    PARSE --> RERANK
    RERANK -->|"Final score + rank delta + matched tags"| UI
```

### Core Retrieval Mechanics

1. **Normalized Shared Embedding Space**: Catalog product images are batch-encoded with OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`), L2-normalized, and indexed in `faiss.IndexFlatIP(512)` so inner product equals exact cosine similarity.
2. **Weighted Query Vector Arithmetic**: Given normalized visual vector $\hat{v}_{\text{img}}$, optional text modifier vector $\hat{v}_{\text{txt}}$, and fusion slider weight $\alpha \in [0, 1]$ (default `0.35`):
   $$q = \frac{(1 - \alpha)\,\hat{v}_{\text{img}} + \alpha\,\hat{v}_{\text{txt}}}{\|(1 - \alpha)\,\hat{v}_{\text{img}} + \alpha\,\hat{v}_{\text{txt}}\|_2}$$
3. **Zero-Shot Anchor Preservation**: When an external photo is uploaded without a catalog `reference_item_id`, `ClipEncoder.infer_category()` runs zero-shot CLIP classification across catalog categories (with top-1 FAISS visual neighbor fallback below `0.22` confidence) so modifiers such as `"darker color"` preserve garment category automatically.
4. **Pairwise Metadata Re-Ranking**: Scores top FAISS candidates against parsed intent across `(category, color, style, tone)`, adds a pool-relative pairwise margin adjustment, and blends with CLIP cosine similarity ($s_{\text{final}} = (1 - \beta)\,s_{\text{clip}} + \beta\,s_{\text{attr}}$, $\beta = 0.22$) while surfacing `baseline_rank` and `rank_delta`.

---

## Benchmark Evaluation (`eval/results.json`)

Evaluated on **360 real fashion products** seeded from [`ashraq/fashion-product-images-small`](https://huggingface.co/datasets/ashraq/fashion-product-images-small) paired with `384x512` studio imagery from [`ceyda/fashion-products-small`](https://huggingface.co/datasets/ceyda/fashion-products-small) across **60 balanced multimodal queries** (`style_shift`, `tone_shift`, and `joint_refinement`; average `12.95` ground-truth targets per query derived directly from dataset taxonomy labels without parser leakage; measured on `cuda` with `fusion_weight=0.35`, `rerank_weight=0.22`):

| Retrieval Mode | Recall@5 | Recall@10 | Hit@5 | Hit@10 | MRR@10 | p50 Latency | p95 Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Image-Only Baseline** | 0.0524 | 0.1215 | 38.3% | 60.0% | 0.2501 | 0.19 ms | 0.25 ms |
| **Multimodal Fusion (`alpha=0.35`)** | 0.0784 | 0.1795 | 45.0% | 71.7% | 0.3008 | 6.97 ms | 8.76 ms |
| **Multimodal + Pairwise Re-Ranker** | **0.3580** | **0.5800** | **95.0%** | **100.0%** | **0.8343** | 7.32 ms | 10.00 ms |

### Recall@10 by Query Category

| Query Type | Image-Only | Multimodal Fusion | Multimodal + Re-Ranker |
| --- | ---: | ---: | ---: |
| **Style Shift** (e.g., `"same jacket but formal"`) | 0.0725 | 0.0979 | **0.3908** |
| **Tone Shift** (e.g., `"darker color"`, `"lighter shade"`) | 0.1427 | 0.1747 | **0.6848** |
| **Joint Color + Style Refinement** | 0.1492 | 0.2661 | **0.6643** |

---

## Documented Failure Modes & Trade-Offs

- **CLIP Negation & Compositional Limits**: OpenCLIP text embeddings treat modifiers near-additively; negative phrasings (e.g., `"not black"`, `"no stripes"`) can inadvertently pull the query vector *toward* the negated token. Currently mitigated for positive attribute shifts; explicit negation filtering requires negative vector projection or a cross-encoder reranker.
- **Fusion Weight ($\alpha$) Sensitivity**: Setting $\alpha \ge 0.75$ erases fine-grained visual silhouette and fabric cues from the anchor image, whereas $\alpha \le 0.15$ allows bright anchor backgrounds or dominant colors to overpower text edits like `"darker color"`.
- **Full-Body Outfit Photos**: Zero-shot anchor category inference classifies a single dominant object per image. Full-body street photography with multiple garments may anchor on the primary silhouette unless the user selects an explicit `Category filter`.
- **Metadata Coverage Dependency**: When catalog entries lack clean `(category, color, style, tone)` attributes, the pairwise re-ranker safely degrades to neutral (`attribute_score = 0.0`), preserving pure OpenCLIP ranking without failure.

---

## Project Structure

```text
├── .github/workflows/ci.yml   # Automated backend pytest + frontend lint/build CI
├── backend/
│   ├── app/
│   │   ├── config.py          # Relative-path Pydantic settings
│   │   ├── encoder.py         # OpenCLIP ViT-B-32 image/text + zero-shot classifier
│   │   ├── index_store.py     # FAISS IndexFlatIP persistence & search
│   │   ├── query_parser.py    # Longest-match compound attribute intent parser
│   │   ├── reranker.py        # Pairwise metadata alignment & rank-delta telemetry
│   │   ├── search_service.py  # End-to-end multimodal fusion pipeline
│   │   └── main.py            # FastAPI routes (/health, /api/catalog, /api/search, /images)
│   ├── tests/                 # Offline-safe pytest unit & API contract suite
│   └── requirements.txt
├── frontend/                  # Next.js 16 + Tailwind CSS v4 + Radix UI workbench
├── scripts/
│   ├── seed_dataset.py        # Stratified HuggingFace downloader (+ --synthetic CI mode)
│   └── build_index.py         # Batch OpenCLIP encoder + FAISS index builder
├── eval/
│   ├── benchmark.py           # Recall@5/10, Hit@5/10, MRR@10 & latency evaluator
│   └── results.json           # Saved benchmark metrics
└── LICENSE                    # MIT License
```

---

## Local Setup & Quickstart

### 1. Backend Setup, Dataset Seeding & Indexing

```bash
python -m venv backend/.venv
# Windows PowerShell:
backend\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source backend/.venv/bin/activate

pip install -r backend/requirements.txt

# 1. Seed 360 real fashion products & studio images from HuggingFace
python scripts/seed_dataset.py --limit 360

# 2. Build OpenCLIP ViT-B-32 embeddings and FAISS IndexFlatIP
python scripts/build_index.py

# 3. Start FastAPI server on http://localhost:8000
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

*(For offline CI or quick smoke checks without downloading external imagery, run `python scripts/seed_dataset.py --synthetic`.)*

### 2. Frontend Setup

```bash
cd frontend
cp .env.example .env.local   # Optional: defaults to http://localhost:8000
npm install
npm run dev                  # Serves UI on http://localhost:3000
```

### 3. Tests & Evaluation Benchmark

```bash
# Unit & FastAPI contract tests (offline-safe via synthetic encoder fixtures)
cd backend && pytest -v

# Re-run full OpenCLIP + FAISS retrieval benchmark
python eval/benchmark.py
```

---

## API Reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Model status, device (`cuda`/`cpu`), index readiness, and vector count |
| `GET` | `/api/catalog` | Paginated catalog items and `categories` / `colors` / `styles` facets |
| `POST` | `/api/search` | `multipart/form-data` search accepting `image`, `reference_item_id`, `text`, `fusion_weight`, `rerank`, `top_k`, and `category_filter` |
| `GET` | `/images/{file}` | Static product studio images |

---

## License

Released under the [MIT License](LICENSE).
