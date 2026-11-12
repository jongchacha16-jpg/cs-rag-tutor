from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM (OpenAI 호환 규격). LLM_BASE_URL 교체로 Gemini/Groq/OpenRouter 전환 가능
    llm_api_key: str = ""
    llm_model: str = "gpt-4.1-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    # 출력 토큰 상한 파라미터 이름. 신형 OpenAI 모델은 max_completion_tokens 를 요구하고
    # 구형/호환 엔드포인트(Gemini compat, Groq 등)는 max_tokens 를 받는다.
    llm_max_tokens_param: str = "max_tokens"
    # (구) Anthropic — core/anthropic.py 하위 호환용
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-fable-5-1"
    # Langfuse 관측 (Cloud Hobby). 키가 비면 계측 전체가 no-op 이 된다.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"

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
