"""Application settings, read from environment variables (and `.env` locally)."""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_model: str = "anthropic:claude-sonnet-5-5"
    llm_temperature: float = 0.0
    # Dollars per million tokens for the dashboard's cost estimate. Empty = the built-in
    # price list for Claude models.
    llm_input_price: float | None = None
    llm_output_price: float | None = None

    database_url: str | None = None

    # Hosted embeddings, e.g. "openai:text-embedding-3-small". Empty = local hashing model.
    embeddings_model: str | None = None

    # Cohere rerank. Empty key = local reranker.
    cohere_api_key: str | None = None
    rerank_model: str = "rerank-v3.5"

    # Account tools: call them directly, or load them from the MCP server.
    account_tools: Literal["direct", "mcp"] = "direct"
    # Streamable-HTTP URL of the MCP server. Empty = start it over stdio.
    account_tools_mcp_url: str | None = None

    # How the supervisor routes each turn: with the chat model (llm) or keyword rules.
    triage: Literal["llm", "keyword"] = "llm"

    # How retrieved documents are graded and weak queries rewritten.
    rag_grading: Literal["llm", "lexical"] = "llm"

    # Prompt-injection screening of customer messages: patterns only (keyword), patterns
    # plus a model check of suspicious messages (llm), or none (off).
    injection_check: Literal["keyword", "llm", "off"] = "keyword"

    # Check answers against what the agent looked up before sending them: with the chat
    # model (llm), by matching numbers, ids and emails (lexical), or not at all (off).
    groundedness_check: Literal["llm", "lexical", "off"] = "llm"

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None

    # Where the agents' prompts come from: the versions in the repo (local), or Langfuse
    # prompt management (langfuse), using the prompts with this label.
    prompt_source: Literal["local", "langfuse"] = "local"
    prompt_label: str = "production"

    # Rate limits per client IP for chat messages (ratings get three times as many).
    # Counters live in Upstash Redis when its REST URL and token are set, else in memory.
    rate_limit_enabled: bool = True
    rate_limit_per_minute: int = 10
    rate_limit_per_day: int = 200
    upstash_redis_rest_url: str | None = None
    upstash_redis_rest_token: str | None = None

    # Public demo: show made-up customers to try, and open the approval queue and dashboard
    # to visitors (all data is seed data).
    demo_mode: bool = False

    # Protects the admin API (refund approvals). Empty = open, for local development only.
    admin_token: str | None = None

    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173"]
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
