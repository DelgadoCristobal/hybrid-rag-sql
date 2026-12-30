from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_model: str = "gemini/gemini-3.5-flash-lite"
    ollama_api_base: str = "http://localhost:11434"
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    storage_dir: Path = Path("storage")
    chunk_max_chars: int = 500
    dense_top_k: int = 10
    bm25_top_k: int = 10
    rrf_k: int = 60
    rrf_top_k: int = 10
    use_reranker: bool = False
    rerank_top_k: int = 4
    rerank_min_score: float = 0.0
    rerank_max_chars: int = 1600
    abstention_min_score: float = 0.53
    sql_max_rows: int = 50
    sql_timeout_seconds: float = 2.0
    sql_max_steps: int = 5_000_000
    sql_schema_max_tables: int = 8
    max_upload_bytes: int = 25 * 1024 * 1024
    max_file_bytes: int = 25 * 1024 * 1024
    max_pdf_pages: int = 500
    max_zip_uncompressed_bytes: int = 100 * 1024 * 1024
    max_zip_ratio: float = 100.0
    table_acl_path: Optional[Path] = None
    require_access_context: bool = False

    @property
    def docs_db_path(self) -> Path:
        return self.storage_dir / "docs.db"

    @property
    def tables_db_path(self) -> Path:
        return self.storage_dir / "tables.db"


settings = Settings()
