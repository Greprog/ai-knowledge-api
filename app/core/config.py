from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SentenceTransformersSettings(BaseModel):
    model_name: str = "BAAI/bge-small-en-v1.5"
    model_revision: str = "main"
    normalize: bool = True
    device: str = "cuda"
    cache_folder: str | None = None
    local_files_only: bool = False
    query_prompt: str = (
        "Represent this sentence for searching relevant passages: "
    )


class IngestionStorageSettings(BaseModel):
    local_dir: str = "data/ingestion"
    max_file_size_bytes: int = 50 * 1024 * 1024

class AnsweringSettings (BaseModel):
    default_top_k: int = 10
    default_min_score: float | None = None
    max_history_turns: int = 6


class Settings(BaseSettings):
    database_url: str
    redis_url: str

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:4b"
    ollama_timeout_seconds: float = 120.0

    storage: IngestionStorageSettings = Field(
        default_factory=IngestionStorageSettings
    )

    embeddings: SentenceTransformersSettings = Field(
        default_factory=SentenceTransformersSettings
    )

    answering: AnsweringSettings = Field(
        default_factory=AnsweringSettings
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_nested_delimiter="__",
    )


settings = Settings()
