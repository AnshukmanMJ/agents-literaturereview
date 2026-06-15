from pydantic_settings import BaseSettings, SettingsConfigDict

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    openai_api_key: str = ""
    openrouter_api_key: str = ""

    database_url: str = "postgresql+asyncpg://user:pass@localhost:5432/lit_review"
    redis_url: str = "redis://localhost:6379/0"

    decomposer_model: str = "nvidia/llama-3.3-nemotron-super-49b-v1.5"
    retriever_model: str = "nvidia/nemotron-3-nano-30b-a3b"
    extractor_model: str = "nvidia/nemotron-3-nano-30b-a3b"
    conflict_model: str = "nvidia/llama-3.3-nemotron-super-49b-v1.5"
    synthesis_model: str = "nvidia/llama-3.3-nemotron-super-49b-v1.5"
    guardrails_model: str = "nvidia/llama-3.3-nemotron-super-49b-v1.5"

    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    max_papers_per_query: int = 10
    citation_hop_depth: int = 1
    max_supervisor_turns: int = 10
    max_subagent_turns: int = 3
    short_term_message_cap: int = 20
    tool_cache_ttl_seconds: int = 86400

    @property
    def use_openrouter(self) -> bool:
        return bool(self.openrouter_api_key)


settings = Settings()
