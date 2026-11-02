from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 무료 LLM API (OpenAI 호환; 기본 Google Gemini 무료 티어)
    llm_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    # (구) Anthropic — core/anthropic.py 하위 호환용
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-fable-5-1"
    embed_provider: str = "voyage"  # voyage | local
    voyage_api_key: str = ""
    database_url: str
    youtube_api_key: str = ""

    # 튜터 원가 통제
    free_daily_quota: int = 5
    free_max_tokens: int = 600
    paid_max_tokens: int = 1500
    history_turns: int = 6
    top_k: int = 6
    min_similarity: float = 0.35


settings = Settings()
