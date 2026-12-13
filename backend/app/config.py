"""Runtime settings resolved relative to repository root."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_data_dir() -> Path:
    vercel_data = BACKEND_ROOT / "vercel_data"
    if (vercel_data / "index" / "products.faiss").exists():
        return vercel_data
    return REPO_ROOT / "data"


class Settings(BaseSettings):
    """Application settings configurable via environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    openclip_model: str = "ViT-B-32"
    openclip_pretrained: str = "laion2b_s34b_b79k"
    embedding_dim: int = 512

    data_dir: Path = Field(default_factory=_default_data_dir)
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    default_fusion_weight: float = 0.35
    rerank_weight: float = 0.22
    max_upload_bytes: int = 10 * 1024 * 1024

    @property
    def resolved_data_dir(self) -> Path:
        if self.data_dir.is_absolute():
            return self.data_dir
        return (REPO_ROOT / self.data_dir).resolve()

    @property
    def images_dir(self) -> Path:
        return self.resolved_data_dir / "images"

    @property
    def index_dir(self) -> Path:
        return self.resolved_data_dir / "index"

    @property
    def catalog_path(self) -> Path:
        return self.resolved_data_dir / "catalog.json"

    @property
    def faiss_index_path(self) -> Path:
        return self.index_dir / "products.faiss"

    @property
    def embeddings_path(self) -> Path:
        return self.index_dir / "embeddings.npy"

    @property
    def index_metadata_path(self) -> Path:
        return self.index_dir / "metadata.json"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
