from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["ollama", "vllm"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    ollama_url: str = "http://127.0.0.1:11434"
    generator_url: str = ""
    verifier_url: str = ""
    vision_url: str = ""
    embedding_url: str = ""
    generator_provider: Provider = "ollama"
    verifier_provider: Provider = "ollama"
    vision_provider: Provider = "ollama"
    embedding_provider: Provider = "ollama"
    generator_api_key: SecretStr = SecretStr("")
    verifier_api_key: SecretStr = SecretStr("")
    vision_api_key: SecretStr = SecretStr("")
    embedding_api_key: SecretStr = SecretStr("")
    generator_family: str = ""
    verifier_family: str = ""
    generator_model: str = ""
    verifier_model: str = ""
    vision_model: str = ""
    embedding_model: str = ""
    model_context: int = Field(default=16384, ge=2048)
    model_max_tokens: int = Field(default=4096, ge=128)
    ollama_think: bool = False  # Reasoning traces multiply latency; enable only on fast hardware.
    reranker_url: str = ""
    reranker_model: str = ""
    reranker_api_key: SecretStr = SecretStr("")
    reranker_enabled: bool = True
    reranker_min_score: float | None = None  # Set only after dev-set calibration for this exact model.
    retrieval_candidates: int = Field(default=40, ge=8, le=200)
    retrieval_top_k: int = Field(default=8, ge=1, le=20)
    novelty_threshold: float = Field(default=0.85, ge=0, le=1)
    vector_backend: Literal["qdrant", "memory"] = "qdrant"
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: SecretStr = SecretStr("")
    qdrant_collection_prefix: str = "course_units"
    database_url: str = "sqlite:///data/study.db"
    redis_url: str = "redis://127.0.0.1:6379/0"
    queue_mode: str = "rq"
    model_timeout: float = Field(default=180, gt=0)
    data_dir: Path = Path("data")
    max_upload_mb: int = Field(default=250, ge=1)
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "auto"
    whisper_compute_type: str = "default"
