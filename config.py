# config.py
# Centralised, environment-driven configuration.
# Override any of these via environment variables or a .env file.
# Example: API_KEY=supersecret123 N_CLUSTERS=6 python main.py

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # --- Model ---
    sbert_model_name: str = Field(
        default="sentence-transformers/all-mpnet-base-v2",
        description="SBERT model used for embedding audience profiles and content metadata.",
    )
    n_clusters: int = Field(default=5, description="Number of audience segments (K-Means k).")
    embedder_load_timeout_seconds: int = Field(
        default=20,
        description=(
            "Max seconds to wait for the SBERT model to load (e.g. download from "
            "HuggingFace Hub). Prevents startup hanging indefinitely if the model "
            "host is unreachable. Fails fast instead."
        ),
    )

    # --- Matching thresholds ---
    reject_threshold: float = Field(
        default=0.30, description="Below this cosine similarity, content is auto-rejected."
    )
    strong_match_threshold: float = Field(
        default=0.50, description="Above this cosine similarity, content is a strong match."
    )

    # --- Security ---
    api_key: str = Field(
        default="dev-only-change-me",
        description="Required via X-API-Key header for write endpoints (/train, /match, /match/batch).",
    )
    require_auth: bool = Field(
        default=True, description="If False, disables API key checks (local dev convenience)."
    )

    # --- Logging ---
    log_level: str = Field(default="INFO")
    log_json: bool = Field(
        default=False,
        description="Emit logs as JSON (for log aggregators). Plain text otherwise.",
    )

    # --- Service ---
    service_name: str = "audience-matching-service"
    environment: str = Field(default="development")  # development | staging | production

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
