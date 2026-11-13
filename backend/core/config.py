from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM (OpenAI 호환 규격). LLM_BASE_URL 교체로 Gemini/Groq/OpenRouter 전환 가능
    llm_api_key: str = ""
    llm_model: str = "gpt-4.1-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    # 출력 토큰 상한 파라미터 이름. 신형 OpenAI 모델은 max_completion_tokens 를 요구하고
    # 구형/호환 엔드포인트(Gemini compat, Groq 등)는 max_tokens 를 받는다.
    # 오타가 들어가면 호환 엔드포인트는 알 수 없는 필드를 조용히 무시한다 — 그러면 출력
    # 상한이 사라지고 free_max_tokens/paid_max_tokens 원가 통제가 무력화된다. Literal 로 막는다.
    llm_max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    # (구) Anthropic — core/anthropic.py 하위 호환용
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-fable-5-1"
    # Langfuse 관측 (Cloud Hobby). 키가 비면 계측 전체가 no-op 이 된다.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    # 리전별 호스트. 키는 리전에 묶여 있으므로 기본값을 두지 않는다 —
    # 키만 설정하고 호스트를 빼면 다른 리전으로 가서 인증이 실패한다.
    langfuse_base_url: str = ""
    langfuse_service_name: str = "cs-rag-tutor-backend"
    langfuse_environment: str = "local"

    # voyage: 무료 티어이지만 결제수단 없으면 3 RPM / 10K TPM 으로 대량 인덱싱 불가
    # openai: LLM 과 같은 키. text-embedding-3-small + dimensions=1024 ($0.02/1M)
    # local : 키 불필요, bge-m3 약 2GB 다운로드
    embed_provider: Literal["voyage", "openai", "local"] = "voyage"
    voyage_api_key: str = ""
    database_url: str
    youtube_api_key: str = ""

    # 위키 크롤링. Wikimedia 로봇 정책은 **연락처를 포함한 User-Agent** 를 요구하고,
    # 없거나 불충분하면 403 "Please respect our robot policy" 를 돌려준다.
    # https://w.wiki/4wJS — 직접 돌릴 때는 자신의 연락처로 바꾸는 것이 옳다.
    wiki_user_agent: str = ("cs-rag-tutor/0.1 "
                            "(https://github.com/jongchacha16-jpg/cs-rag-tutor) httpx")
    wiki_concurrency: int = 4
    # 요청 간 최소 간격(초). Wikimedia 는 익명 클라이언트에 낮은 한도를 적용하고
    # 초과하면 429 를 돌려준다. 0.5 → 초당 2회.
    wiki_min_interval: float = 0.5
    wiki_max_retries: int = 4
    # 후보가 limit 보다 많을 때의 표본 추출 시드. 고정값이라 결과가 재현된다.
    wiki_sample_seed: int = 0

    # 튜터 원가 통제
    free_daily_quota: int = 5
    free_max_tokens: int = 600
    paid_max_tokens: int = 1500
    history_turns: int = 6
    top_k: int = 6
    min_similarity: float = 0.35


settings = Settings()
