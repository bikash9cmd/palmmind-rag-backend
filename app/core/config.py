"""Application settings, read from environment variables (and `.env`)."""

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Storage
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6335"
    qdrant_collection: str = "documents"

    # Models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    llm_api_key: str = ""
    llm_base_url: str | None = None
    llm_model: str = "openai.gpt-oss-120b-1:0"
    llm_timeout_s: float = 30.0

    # Ingestion
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)
    max_upload_mb: int = Field(default=10, gt=0)

    # Retrieval and memory
    retrieval_top_k: int = Field(default=4, gt=0)
    retrieval_min_score: float = 0.3
    memory_max_messages: int = Field(default=20, gt=0)
    memory_ttl_s: int = Field(default=24 * 3600, gt=0)

    # Booking: relative dates ("tomorrow") are resolved in this timezone.
    timezone: str = "Asia/Kathmandu"

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
