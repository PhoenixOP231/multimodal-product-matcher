"""OpenCLIP ViT-B-32 vision-language encoder with zero-shot anchor category inference."""

from __future__ import annotations

from pathlib import Path
import os
from typing import Protocol
import numpy as np
from PIL import Image
import torch

BACKEND_ROOT = Path(__file__).resolve().parents[1]


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector (safe against zero vectors)."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return (arr / norm).astype(np.float32)


class EncoderProtocol(Protocol):
    """Minimal encoder interface for production and offline unit test fakes."""

    model_name: str
    pretrained: str
    device: str
    embedding_dim: int

    def encode_image(self, image: Image.Image) -> np.ndarray: ...
    def encode_text(self, text: str) -> np.ndarray: ...
    def infer_category(
        self, image_vec: np.ndarray, categories: list[str]
    ) -> tuple[str | None, float]: ...


class ClipEncoder:
    """Lazy-initialized OpenCLIP encoder returning unit-norm float32 embeddings."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.embedding_dim = 512

        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._category_cache: dict[tuple[str, ...], np.ndarray] = {}

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        bundled_hf = BACKEND_ROOT / ".hf_cache"
        if bundled_hf.exists():
            os.environ.setdefault("HF_HOME", str(bundled_hf))
            os.environ.setdefault("HF_HUB_CACHE", str(bundled_hf / "hub"))
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained
        )
        model.eval()
        model.to(self.device)
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)

        with torch.no_grad():
            dummy = self._tokenizer(["catalog probe"]).to(self.device)
            feat = self._model.encode_text(dummy)
            self.embedding_dim = int(feat.shape[-1])

    def encode_image(self, image: Image.Image) -> np.ndarray:
        self._ensure_loaded()
        assert self._preprocess is not None and self._model is not None
        rgb = image.convert("RGB")
        tensor = self._preprocess(rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_image(tensor).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return feats.squeeze(0).cpu().numpy().astype(np.float32)

    def encode_images_batch(
        self, images: list[Image.Image], batch_size: int = 32
    ) -> np.ndarray:
        self._ensure_loaded()
        assert self._preprocess is not None and self._model is not None
        vectors: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            tensors = torch.stack([self._preprocess(img.convert("RGB")) for img in batch]).to(
                self.device
            )
            with torch.no_grad():
                feats = self._model.encode_image(tensors).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            vectors.append(feats.cpu().numpy().astype(np.float32))
        if not vectors:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        return np.vstack(vectors)

    def encode_text(self, text: str) -> np.ndarray:
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        tokens = self._tokenizer([text]).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_text(tokens).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return feats.squeeze(0).cpu().numpy().astype(np.float32)

    def encode_texts_batch(self, texts: list[str]) -> np.ndarray:
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        tokens = self._tokenizer(texts).to(self.device)
        with torch.no_grad():
            feats = self._model.encode_text(tokens).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return feats.cpu().numpy().astype(np.float32)

    def infer_category(
        self, image_vec: np.ndarray, categories: list[str]
    ) -> tuple[str | None, float]:
        """Zero-shot CLIP category prediction for uploaded photos."""
        clean_cats = tuple(sorted({c.strip().lower() for c in categories if c.strip()}))
        if not clean_cats:
            return None, 0.0

        if clean_cats not in self._category_cache:
            prompts = [f"a studio product photo of {cat}" for cat in clean_cats]
            self._category_cache[clean_cats] = self.encode_texts_batch(prompts)

        cat_matrix = self._category_cache[clean_cats]
        unit_vec = l2_normalize(image_vec)
        sims = cat_matrix @ unit_vec
        # Convert scaled cosine logits into zero-shot confidence
        exp_logits = np.exp((sims - float(np.max(sims))) * 25.0)
        probs = exp_logits / float(np.sum(exp_logits))
        best_idx = int(np.argmax(probs))
        return clean_cats[best_idx], float(probs[best_idx])
