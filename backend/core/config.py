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
    # 코퍼스 유사도 하한. 미달이면 chain.py 가 "관련 자료의 유사도가 낮아 일반 지식
    # 위주로 답합니다" 주의문을 띄운다(답변을 막지는 않는다).
    #
    # 0.35 → 0.25 (2026-11-20 실측, 질의 85건 = 본문 71 + 범위 밖 14).
    # 0.35 는 **한국어 질의를 다루기 전에** 정해진 값이었다. 순수 한국어 질의는 정답
    # 문서를 1위로 찾아도 0.25~0.28 이어서, 맞은 답변에 주의문이 떴다 —
    # `데드락 발생의 4가지 필요조건은?` 이 Deadlock 을 1위로 찾고도 max_sim 0.2824 로
    # 주의문을 받았다. 신뢰를 깎는 거짓 경고다.
    #
    # 용어사전 확장(τ=0.35) 적용 후 분포가 깔끔히 갈린다:
    #   검색 성공 0.256~0.725 (중위 0.570) / 범위 밖 0.112~0.242
    # 0.25 에서 **성공에 오발동 0/60, 범위 밖 올바른 발동 14/14**.
    # 다만 틈새가 0.242~0.256 으로 **좁다**(0.014). 85건 표본에서 나온 값이므로
    # Langfuse 의 `max_sim`/`below_threshold` 로 계속 관찰해야 한다.
    #
    # 한계: 검색이 '자신 있게 틀린' 경우(본문 질의인데 오답 문서, max_sim 0.362~0.595)
    # 는 이 게이트로 잡히지 않는다. 유사도는 정답 여부를 모른다.
    min_similarity: float = 0.25
    # 용어사전 의미 매칭 기각 임계값. 코퍼스 쪽 min_similarity 와 **다른 분포에서
    # 나왔다** — 한국어 질의 vs 한국어 개념카드다. 한쪽을 바꿀 때 다른 쪽을 따라
    # 바꾸면 안 된다 (2026-11-20 에 실제로 둘이 갈라졌다: 0.35 / 0.25).
    #
    # **낮추지 말 것.** 2026-11-20 실측(질의 85건)으로 τ 를 낮추면 Recall@5 가
    # 60/71 → 61/71 로 +1 오르지만, 범위 밖 질의가 확장되면서 그 질의의 max_sim 이
    # 0.242 → **0.572(τ=0.30) / 0.604(τ=0.25)** 로 치솟는다. 검색 성공의 중위값이
    # 0.563 이므로 **환각 게이트가 범위 밖 질의를 구분할 수 없게 된다.**
    # +1 재현율과 게이트 전체를 바꾸는 거래이므로 하지 않는다.
    #
    # 0.35 는 네거티브를 전부 기각하는 가장 낮은 값이다(2026-11-13 τ 스윕:
    # macro-F1 0.809@0.35 / 0.810@0.38 로 평평, 네거티브 기각 10/10).
    # 대가는 남아 있다 — `데드락…`(0.313)처럼 턱걸이로 놓치는 본문 질의가 있고,
    # `점심 메뉴 추천해줘`(0.346)가 턱걸이로 기각된다. 분포가 겹쳐 완벽한 τ 는 없다.
    glossary_min_similarity: float = 0.35
    # 용어사전 카드 전용 임베딩 모델. **코퍼스와 다른 모델을 쓴다.**
    #
    # 왜 (2026-11-20 실측, 카드 200건 / 질의 14건):
    #   | | 3-small | 3-large |
    #   | Recall@1 | 1/10 | **4/10** |
    #   | Recall@3 | 3/10 | **7/10** |
    #   | 네거티브 top1 상한 | 0.346 | **0.264** |
    # 양성이 오르면서 네거티브 밴드가 내려가 **분리도가 같이 좋아진다** — τ 겹침의
    # 뿌리였던 부분이다. `3-small` 은 한국어 판별력이 거의 없었다:
    # "후입선출 자료구조" → 1위 삽입 정렬, "선입선출 자료구조" → 1위 트리.
    #
    # 비대칭 선택이 가능한 이유는 **규모 차이**다. 카드는 200건(85k 토큰)이라
    # 3-large 로 올려도 $0.011 한 번이지만, 코퍼스는 3,310청크(802k 토큰)로
    # 3-large 재인덱싱이 $0.104 이고 비가역이다. 비싼 모델을 작은 쪽에만 쓴다.
    #
    # `dimensions=1024` 를 쓰므로 Vector(1024) 스키마는 그대로다.
    # **바꾸면 용어사전을 반드시 재구축해야 한다** — 카드와 질의가 다른 모델로
    # 임베딩되면 점수가 조용히 무의미해진다. `Concept.embed_model` 에 기록해 두고
    # lookup 이 불일치를 발견하면 바로 멈춘다.
    glossary_embed_model: str = "text-embedding-3-large"
    # 용어사전 확장을 검색에 쓸지. 끄면 원문 질의만 검색한다(구 동작).
    # 켜면 검색 호출이 2배가 된다 — 원문과 확장 질의를 각각 검색해 RRF 로 융합한다.
    # 실측(2026-11-13, 코퍼스 206문서/3,310청크, 질의 45건) Recall@5:
    #   원문만 0.667 / 확장으로 **치환** 0.800 / 원문+확장 **융합** 0.867
    # 치환은 서술형에서 순증이 0 이었다(10건 획득, 4건 상실). 주입한 용어의 유사도가
    # 0.29→0.57 로 치솟아 원문의 정답 히트를 밀어내기 때문이다. 융합은 상실이 0 이다.
    glossary_expand: bool = True

    # LangGraph 멀티에이전트 아키텍처 전환 및 기능 스위치 (기본 classic 유지로 A/B 비교 보장)
    rag_engine: Literal["classic", "langgraph"] = "classic"
    langgraph_enable_crag: bool = True
    # 비-HITL 기본 OFF (2026-11-27 실측: 지연 -21%·비용 -18%). HITL 활성 시 graph.py 에서 강제 ON.
    langgraph_enable_evaluator: bool = False
    langgraph_enable_hitl: bool = False
    # 외부 웹 검색 선택적 슬롯 (기본 OFF — 어휘문서 미매칭·저유사도·모호 질문 시 조건부 작동)
    langgraph_enable_web_search: bool = False
    langgraph_checkpointer: Literal["memory", "postgres"] = "memory"
    langgraph_max_hitl_iterations: int = 3
    # 평가(Judge) 전용 모델 — 비어 있으면 llm_model 재사용
    judge_model: str = ""
    tavily_api_key: str = ""


settings = Settings()
