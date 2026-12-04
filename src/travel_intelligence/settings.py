from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["gemini", "openai", "anthropic"]
EmbeddingProvider = Literal["gemini", "openai"]

API_KEY_FIELDS: dict[Provider, str] = {
    "gemini": "google_api_key",
    "openai": "openai_api_key",
    "anthropic": "anthropic_api_key",
}


class Settings(BaseSettings):
    """Configuración del sistema. Se lee de las variables de entorno y del archivo .env, y se valida al arrancar."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM
    llm_provider: Provider = "gemini"
    llm_model: str = Field(min_length=1)
    llm_temperature: float = Field(default=0.0, ge=0, le=2)
    llm_max_tokens: int = Field(default=2048, gt=0)
    llm_timeout_seconds: float = Field(default=60, gt=0)
    llm_requests_per_minute: float = Field(default=10, gt=0)
    llm_input_price_per_mtok: float = Field(default=0.0, ge=0, description="USD por millón de tokens de entrada")
    llm_output_price_per_mtok: float = Field(default=0.0, ge=0, description="USD por millón de tokens de salida")
    embedding_provider: EmbeddingProvider = "gemini"
    embedding_model: str = Field(min_length=1)
    google_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    # RAG
    pinecone_api_key: SecretStr
    pinecone_index_name: str = Field(min_length=1)
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    rag_top_k: int = Field(default=5, gt=0)
    rag_bm25_weight: float = Field(default=0.3, ge=0, le=1)
    rag_corpus_ttl_seconds: int = Field(default=600, gt=0)
    data_dir: Path = Path("data/agencies")

    # Jobs, persistencia y agentes
    redis_url: SecretStr
    job_ttl_seconds: int = Field(default=7 * 24 * 3600, gt=0)
    max_concurrent_jobs: int = Field(default=5, gt=0)
    supervisor_max_steps: int = Field(default=8, gt=0)

    # Observabilidad
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "travel-intelligence-system"
    prompt_version: str = "v1"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Pantalla web: solo en una máquina de desarrollo, la pantalla puede leer las API keys de .agency_keys.json
    demo_local_keys: bool = False

    @model_validator(mode="after")
    def check_api_keys(self) -> "Settings":
        for setting, provider in (("LLM_PROVIDER", self.llm_provider), ("EMBEDDING_PROVIDER", self.embedding_provider)):
            if self.api_key_for(provider) is None:
                env_var = API_KEY_FIELDS[provider].upper()
                raise ValueError(f"{setting}={provider} needs {env_var} in the environment or .env")
        return self

    def api_key_for(self, provider: Provider) -> SecretStr | None:
        return getattr(self, API_KEY_FIELDS[provider])

    @property
    def rag_weights(self) -> tuple[float, float]:
        """Pesos (BM25, vectorial) del EnsembleRetriever."""
        return self.rag_bm25_weight, 1 - self.rag_bm25_weight


@lru_cache
def get_settings() -> Settings:
    return Settings()
