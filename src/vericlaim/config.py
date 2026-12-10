"""Application configuration loaded cleanly from environment variables (.env optional)."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings for VeriClaim. All external services are strictly optional."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = _project_root()
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"

    supabase_url: str = ""
    supabase_anon_key: str = ""

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    fraud_review_threshold: float = 0.55
    fraud_medium_threshold: float = 0.30
    high_amount_threshold_eur: float = 5000.0
    max_file_size_bytes: int = 15 * 1024 * 1024

    @property
    def has_llm(self) -> bool:
        return bool(self.llm_api_key.strip())

    @property
    def contracts_dir(self) -> Path:
        return self.project_root / "data" / "synthetic-dataset" / "contracts"

    @property
    def default_contract_path(self) -> Path:
        return self.contracts_dir / "auto-policy-synthetic.md"

    @property
    def schema_path(self) -> Path:
        return self.project_root / "contracts" / "evidence-store.schema.json"

    @property
    def vehide_dir(self) -> Path:
        return self.project_root / "data" / "vehide"


settings = Settings()
