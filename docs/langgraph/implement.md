# 구현 계획 및 완료 명세서: PostgreSQL RAG DB 모듈화 및 LangGraph 멀티에이전트 아키텍처

> **문서 성격**: `docs/langgraph/` 4대 설계 문서와 `LAR_04_LangGraph_Legal_Agent.ipynb` 패턴을
> `cs-rag-tutor` 백엔드에 통합 구현하기 위한 아키텍처 명세·확정 의사결정·구현 파일 맵·검증 기록이다.
> 운영 경로 관점의 실측 평가 및 보완 과제는 [`평가_2026-11-27.md`](./평가_2026-11-27.md)를 함께 본다.

---

## 1. 목표 (Goal)

현재 `cs-rag-tutor` 백엔드는 **PostgreSQL(`pgvector` HNSW + 영문 GIN FTS) + 206개 CS 개념 용어사전(200건 ok) + 계층적 RRF 하이브리드 검색**을 통해 기준선(Recall@5 **0.903**, 골든셋 종합 **0.900**)을 확보한 상태다.

본 구현의 목표는 두 가지다:
1. **PostgreSQL RAG DB 및 검색 계층 모듈화**: `hybrid.py`, `lookup.py`, `chain.py` 에 흩어진 DB 세션·raw SQL·프로필·대화 이력 접근을 **Repository + Thread-Safe `SubjectRetriever` 계층**으로 분리해, LangGraph 병렬 `Send` 워커와 복수 과목 서브에이전트가 SQLAlchemy 세션 충돌 없이 DB 를 조회할 수 있게 한다. (기존 `/rag/*` 운영 경로 100% 하위 호환)
2. **LangGraph 멀티에이전트 아키텍처 구축**:
   - **7단계 학습자 진단 + 수준별 조건부 엣지** (`RAG_검색분석_및_LangGraph_설계.md`): 배경·난이도(1~5)·목적·약한 영역 산출 및 맞춤형 System Message 조립
   - **Adaptive 다중 도메인 라우팅** (`LAR_04` + `LangGraph_Adaptive_RAG_설계.md`): 규칙 우선 + LLM 보조 라우터로 `llm_fallback` / 단일 과목 / 복수 과목(비교·연계 질문 최대 3과목) 병렬 팬아웃
   - **6개 CS 과목 Corrective RAG 서브그래프 팩토리** (`LAR_04` + `LangGraph_Corrective_RAG_설계.md`): `algorithms`, `os`, `database`, `network`, `architecture`, `software` 서브그래프를 DRY 팩토리로 생성하며, 이중 `Send` Map-Reduce(`correct`/`ambiguous`/`incorrect` 등급 평가 → `ambiguous` 문장 정제 → `Overwrite([])` 라운드 초기화 → `rewrite_query`) 수행
   - **Self-RAG/6축 답변 평가 + HITL 루프** (`LAR_04` + `LangGraph_Self_RAG_설계.md`): 결정론적 `THRESHOLDS` + `judge_error` 오류 격리 후 `interrupt()` + `Command(resume=...)` 로 승인/피드백 재생성(최대 3회) 지원

---

## 2. 확정된 핵심 설계 결정 (Q1~Q4)

| 항목 | 확정 내용 | 근거 |
|---|---|---|
| **Q1. LLM 호출 계층** | **안 A 확정** — 기존 `backend/core/llm.py` (`httpx` + Langfuse v5 계측) 재사용 + `llm_adapter.py` JSON 파서 | `langgraph>=1.0` 만 추가 (`langchain-openai` 미도입), 검증된 토큰·캐시·비용 계측 그대로 유지 |
| **Q2. 외부 웹 검색** | **조건부 선택적 슬롯 확정** — 기본 `OFF`(`LANGGRAPH_ENABLE_WEB_SEARCH=false`), `httpx` 로 Tavily REST 직접 호출 | 스위치 ON + API 키 존재 시 **① 용어사전 미매칭(`abstain`)**, **② 검색 유사도 미달(`max_sim < 0.25`)**, **③ 모호 질문/유효 근거 부족**일 때만 보조 실행해 코퍼스 경계·비용 보호 |
| **Q3. HITL & Checkpointer** | **안 3-A + 하이브리드 팩토리 확정** — 지점 1(진단 확인) + 지점 2(답변 검토) 모두 구현, `LANGGRAPH_ENABLE_HITL` 스위치 제어, `InMemorySaver` 기본 + `PostgresSaver` 전환 슬롯 | 대화 UI 에서는 HITL 활성화, `eval/run_eval.py` 30문항 자동 평가에서는 `enable_hitl=False` 로 무중단 실행 |
| **Q4. 6개 CS 과목 구성** | **팩토리 모듈화 확정** — `build_subject_crag_subgraph(subject)` 로 6과목 동적 생성 | 6과목 모두 PostgreSQL `chunks` 테이블(`subject` 컬럼)을 공유하므로 중복 코드 제거 |

---

## 3. 아키텍처 개요

### 3-1. 계층형 모듈 구조 (PostgreSQL RAG DB ↔ LangGraph Agent)

```mermaid
flowchart TB
    subgraph API["1. API & 평가 진입 계층"]
        R1["routers/rag.py (기존 Classic SSE 유지)"]
        R2["routers/agent.py [NEW] (LangGraph + HITL Resume API)"]
        EV["eval/run_eval.py (--engine classic|langgraph A/B 평가)"]
    end

    subgraph AGENT["2. LangGraph 오케스트레이션 계층 (services/agent/) [NEW]"]
        MG["graph.py (Master Graph: Adaptive Router → Multi-Subject Fan-out → Synthesize → Evaluate → HITL)"]
        PG["profile_graph.py (7단계 진단 + HITL 지점 1 + 수준별 조건부 엣지)"]
        CG["subject_crag.py (6과목 CRAG 서브그래프 팩토리: 이중 Send + Overwrite + 조건부 Web)"]
        EA["evaluator.py (6축 60점 + Self-RAG THRESHOLDS 게이트 + judge_error 격리)"]
        HL["hitl.py (HITL 지점 2 interrupt/resume + InMemorySaver / PostgresSaver 팩토리)"]
        AD["llm_adapter.py (core/llm.py 래퍼 + JSON 파서 + Langfuse 자동 계측)"]
        TL["tools.py (6과목 Retriever 도구 + 조건부 Tavily 웹검색 슬롯)"]
    end

    subgraph RETRIEVAL["3. RAG 검색 계층 (services/retrieval/ & glossary/)"]
        RT["retrieval/retriever.py [NEW] (Thread-Safe SubjectRetriever + 6과목 레지스트리)"]
        HY["retrieval/hybrid.py (기존 계층적 RRF + search_with_meta 확장)"]
        GL["glossary/lookup.py (한→영 용어사전 3경로 + _lex_lock 스레드 안전화)"]
    end

    subgraph DB["4. PostgreSQL 데이터 액세스 계층 (db/)"]
        REPO["db/repositories.py [NEW] (Chunk / Concept / Profile / ChatHistory Repository)"]
        MOD["db/models.py (Document, Chunk, Concept, UserProfile+profile_meta, ChatTurn)"]
        PGDB[("PostgreSQL 16 + pgvector HNSW (1024d MRL) + GIN english FTS")]
    end

    R1 --> HY
    R2 --> MG
    EV --> R1
    EV --> MG
    MG --> PG
    MG --> CG
    MG --> EA
    MG --> HL
    CG --> TL --> RT
    CG --> AD
    EA --> AD
    RT --> HY
    HY --> GL
    HY --> REPO
    GL --> REPO
    PG --> REPO
    HL --> REPO
    REPO --> MOD --> PGDB
```

### 3-2. Master LangGraph 실행 흐름

```mermaid
flowchart TD
    START(("START")) --> CHK_PROF{"저장된 진단 프로파일 또는 level_tier 존재?"}
    CHK_PROF -->|"No (7단계 진단 입력)"| PROF["profile_graph: 7단계 진단 → 종합 카드 → HITL 지점 1 확인(재진단 루프)"]
    CHK_PROF -->|"Yes (기억된 프로파일/직접 질문)"| LVL
    PROF --> LVL{"조건부 엣지 1: 수준별 분기"}

    LVL -->|"1~2/5 (beginner)"| S1["setup_beginner (top_k=4 · 입문 System Msg)"]
    LVL -->|"3/5 (intermediate)"| S2["setup_intermediate (top_k=6 · 중급 System Msg)"]
    LVL -->|"4~5/5 (advanced)"| S3["setup_advanced (top_k=8 · 심화 System Msg)"]

    S1 --> ANALYZE
    S2 --> ANALYZE
    S3 --> ANALYZE

    ANALYZE["analyze_question (Adaptive 라우터)<br/>규칙 우선(범위 밖·6과목 키워드·비교 구문) + LLM 보조 + user_feedback 반영"]

    ANALYZE -->|"범위 밖"| FALLBACK["llm_fallback_node"] --> END(("END"))
    ANALYZE -->|"1~3과목 병렬 Fan-out"| SUB

    subgraph SUB["과목별 Corrective RAG 서브그래프 팩토리 (search_algorithms ~ search_software)"]
        direction TB
        RET["retrieve_docs (Thread-Safe SubjectRetriever)"]
        RET -.->|"1차 Send (hit별 병렬)"| GR["grade_single_hit (correct / ambiguous / incorrect)"]
        GR --> CG["collect_graded_hits (correct→strip, graded_hits=Overwrite([]))"]
        CG -.->|"2차 Send (ambiguous만 병렬)"| RF["refine_single_hit (1~2문장 knowledge strip)"]
        RF --> CR["collect_refined_knowledge (중복제거·정렬, refined_hits=Overwrite([]))"]
        CR -->|"strip 0 & attempts < 1"| RW["rewrite_query"] --> RET
        CR -->|"어휘미매칭·저유사도·모호 + 웹스위치 ON"| WEB["web_search_fallback (Tavily REST)"] --> NGEN
        CR -->|"strip 0 또는 저유사도 (스위치 OFF)"| FBN["fallback_notice"] --> NGEN
        CR -->|"근거 충분"| NGEN["generate_subject_answer"]
    end

    SUB -->|"merge_agent_responses"| SYNTH["synthesize_final_answer<br/>(맞춤형 System Msg + 복수 과목 통합 + 출처 [1]..[n] 재번호)"]
    SYNTH --> EVAL["evaluate_answer (6축 60점 + faithfulness>=0.85 · answer_relevance>=0.80)"]

    EVAL --> HITL_CHK{"enable_hitl?"}
    HITL_CHK -->|"False (자동/평가 모드)"| AUTO{"통과 또는 재시도 한도?"}
    AUTO -->|"PASS / 한도"| APP["approved_node (ChatTurn 저장 선택)"] --> END
    AUTO -->|"FAIL & retry < 2"| SYNTH

    HITL_CHK -->|"True (대화형 HITL 지점 2)"| HREV["human_review_node<br/>interrupt(answer + evaluation_report)"]
    HREV -->|"approved"| APP
    HREV -->|"rejected & iter < 3"| REJ["rejected_node (user_feedback + agent_responses 리셋)"] --> ANALYZE
    HREV -->|"rejected & iter >= 3"| APP
```

---

## 4. 구현 컴포넌트 및 파일 맵

### Component 1: 의존성 및 설정 (`backend/`)
- `backend/requirements.txt` [MODIFY]: `langgraph>=1.0` 추가 (`langgraph==1.2.24` 설치 완료, `langgraph-checkpoint-postgres>=2.0` 선택 설치 주석)
- `backend/core/config.py` & `backend/.env.example` [MODIFY]:
  `rag_engine`, `langgraph_enable_crag`, `langgraph_enable_evaluator`, `langgraph_enable_hitl`,
  `langgraph_enable_web_search`, `langgraph_checkpointer`, `langgraph_max_hitl_iterations`,
  `judge_model`, `tavily_api_key` 추가

### Component 2: PostgreSQL RAG DB 계층 모듈화 (`backend/db/`, `backend/services/retrieval/`)
- `backend/db/models.py` [MODIFY]: `UserProfile.profile_meta` JSON 컬럼 추가
- `backend/db/postgres.py` [MODIFY]: `init_db()` 에 `ALTER TABLE user_profiles ADD COLUMN IF NOT EXISTS profile_meta JSON DEFAULT '{}'::json` 추가 + 끝단 `_verify_schema()` 로 ORM↔실제 테이블 컬럼 드리프트 시끄럽게 감지 + 병렬 워커용 `session_scope()` 컨텍스트 매니저 추가
- `backend/db/repositories.py` [NEW]: `VEC_SQL`/`FTS_SQL`/`SEM_SQL` 일원화 및 `ChunkRepository`, `ConceptRepository`, `ProfileRepository`(`get_tier` 포함), `ChatHistoryRepository` 캡슐화
- `backend/services/retrieval/hybrid.py` [MODIFY]: `ChunkRepository` 연동 + `search_with_meta()` 추가 (`search()` 기존 시그니처·Langfuse 스팬 100% 보존)
- `backend/services/glossary/lookup.py` [MODIFY]: `ConceptRepository` 연동 + 병렬 서브그래프 동시 초기화 방지용 `_lex_lock` 이중검사 락 추가
- `backend/services/retrieval/retriever.py` [NEW]: `RetrievalResult`, 워커별 독립 세션을 여닫는 `SubjectRetriever`, 6과목 레지스트리 `all_subject_retrievers()`

### Component 3: 모듈형 LangGraph 에이전트 패키지 (`backend/services/agent/`)
- `backend/services/agent/state.py` [NEW]: `TutorAgentState`(`user_tier`, `response_max_tokens`, `chat_history` 포함), `SubjectCragState`(`system_message`, `single_subject_mode`, `early_rejected`, `is_final_personalized`, `chat_history` 포함), `InformationStrip`, `GradeWorkerInput`, `RefineWorkerInput`, `merge_agent_responses`, `reduce_unique_hits`, `HAS_LANGGRAPH` 스텁
- `backend/services/agent/llm_adapter.py` [NEW]: `core.llm.client.messages.create` 래퍼(`invoke_text(history=...)` 멀티턴 메시지 지원, `invoke_json`) + 공용 JSON 추출 파서(`parse_json_response`)
- `backend/services/agent/prompts.py` [NEW]: 7단계 진단 선택지, 수준별 프롬프트, `build_personalized_system_message()`, Adaptive/CRAG/Synthesize/Evaluator 프롬프트 상수화
- `backend/services/agent/tools.py` [NEW]: 6과목 PostgreSQL Retriever 도구 + Q2 조건부 `should_trigger_web_search()` 및 `httpx` 기반 `tavily_web_search()`
- `backend/services/agent/profile_graph.py` [NEW]: 7단계 진단 파싱 노드, 종합 프로파일 산출, HITL 지점 1(`make_confirm_profile_node`), `route_after_confirm`, 수준별 설정 노드(`top_k=4/6/8`), `build_diagnosis_graph()`
- `backend/services/agent/subject_crag.py` [NEW]: `build_subject_crag_subgraph(subject)` 팩토리 — 후속 지시어 검색 보강(`_contextualize_query_with_history`) + CRAG 앞단 조기 차단(`early_oos_reject`, LLM 0회) + 이중 `Send` Map-Reduce + `RetryPolicy(max_attempts=3)` + `Overwrite([])` + 단일 과목 개인화·티어 상한 1회 생성
- `backend/services/agent/evaluator.py` [NEW]: 결정론적 `THRESHOLDS`(`faithfulness>=0.85`, `answer_relevance>=0.80`, `total_score>=42/60`) + 6축 60점 리포트 + `judge_error` 격리
- `backend/services/agent/hitl.py` [NEW]: `get_checkpointer()` 팩토리(`InMemorySaver` / `PostgresSaver`) + HITL 지점 2(`human_review_node`, `approved_node`, `rejected_node` 최대 3회 루프)
- `backend/services/agent/graph.py` [NEW]: `build_tutor_master_graph()` (`entry_profile_check` 티어·단기 대화 메모리 자동 로드 + `_LLM_ROUTER_COMPARE_RE` 라우터 오발동 방지 + 6과목 병렬 Fan-out + 단일 과목 `synthesize_final_answer` 단축 + 비-HITL 평가자 기본 OFF / HITL 강제 ON) + Langfuse 트레이싱 래퍼 `run_tutor_agent()`
- `backend/services/tutor/langgraph_tutor.py` [MODIFY]: 기존 import 경로 유지를 위한 하위 호환 re-export 래퍼

### Component 4: FastAPI 라우터 · A/B 평가 하네스 · 테스트
- `backend/routers/agent.py` [NEW] & `backend/main.py` [MODIFY]:
  - `POST /agent/diagnose` — 7단계 진단 실행 및 HITL 지점 1 `interrupt` 카드 반환
  - `POST /agent/diagnose/confirm` — `Command(resume=...)` 로 승인/재진단 + `ProfileRepository` 저장
  - `POST /agent/chat` — Master Graph SSE 실행 (`status` → `sources` → `notice` → `evaluation` → `interrupt|answer` → `done`)
  - `POST /agent/chat/resume` — `Command(resume={"decision", "feedback"})` 로 HITL 지점 2 재개
  - `GET /agent/graph` — `get_graph(xray=True).draw_mermaid()` 시각화 반환
- `backend/eval/run_eval.py` [MODIFY]: `--engine classic|langgraph` 및 `--web-search` CLI 인자 추가
- `backend/tests/test_agent_architecture.py` [NEW]: 신규 통합·단위 테스트 21개 케이스 (작업지시 ⓵·⓶·⓷ 실호출 모킹 + 단기 대화 메모리 검증 포함)

---

## 5. 검증 결과 및 후속 보완 과제

### 5-1. 오프라인 자동 검증 및 실연동 검증 (완료 — 상세: [`평가_2026-11-27.md`](./평가_2026-11-27.md) §11)
- **오프라인 전체 테스트**: `cd backend && .venv/bin/python -m pytest tests/ -q` → **`123 passed in 1.04s`** (기존 102개 회귀 0건 + 신규 21개 통과)
- **X-Ray Mermaid 그래프 검증**: 비-HITL 경량 그래프(`early_oos_reject` 포함, `evaluate_answer`/`human_review` 제외) 및 HITL 전체 그래프(`evaluate_answer`/`human_review`/6과목 중첩 서브그래프 포함) 모두 정상 렌더링 확인
- **실연동 검증 (PostgreSQL + OpenAI API + Langfuse, 총 비용 $0.034)**:
  - `oos-` 6항목: **6/6 통과**, 전 항목 **LLM 1회** (`oos-stock` 18→1회, `oos-identity` 11→1회, 중위 지연 2,308ms, 6항목 합계 $0.001049)
  - `alg-quicksort-worst` 단건 비교: **17,197ms → 8,175ms (−52.5%, classic 1.73×)**, **$0.005227 → $0.002742 (−47.5%, classic 1.50×)**, **11회 → 7회**
  - 3레벨 문체 분화(`beginner`/`intermediate`/`advanced`), 다중 과목 통합(`algorithms`+`os`), 2턴 사용자별 단기 대화 메모리(`chat_turns` 로드·후속 지시어 검색 보강) 모두 실연동 통과

### 5-2. 코드 리뷰·30항목 A/B·단계별 분해 반영 현황 ([`평가_2026-11-27.md`](./평가_2026-11-27.md) · [`작업지시_2026-11-27.md`](./작업지시_2026-11-27.md))

#### 반영 완료 (2026-11-27)
1. **스키마 드리프트 방지 & 진입점 보강 (`평가_2026-11-27.md §8`, classic 세션)**: `create_all()` 이 기존 DB 테이블에 컬럼을 추가하지 않아 기존 DB 에서도 즉사하던 문제를 `db/postgres.py::_verify_schema()` 와 평가 스크립트 3곳(`run_eval.py`, `retrieval_eval.py`, `glossary_eval.py`) `init_db()` 호출로 해소.
2. **라우터 조건부 마운트 & 의존성 격리 (`평가_2026-11-27.md §8`, classic 세션)**: 사용자가 미마운트(2번안)를 택해 `main.py` 가 `RAG_ENGINE=langgraph` 일 때만 `from routers import agent` + `app.include_router(agent.router)` 를 실행. 기본값 `classic` 에서는 `/agent/*` 가 노출되지 않아 쿼터 비대칭과 `langgraph` 의존성 결합을 함께 차단.
3. **범위 밖 질문 CRAG 앞단 조기 차단 (`작업지시 ⓵`)**: `subject_crag.py` 의 `retrieve_docs` 직후 `below_threshold and glossary_route in ("skip", "abstain")` 이면 `early_oos_reject` 노드(LLM 0회)로 채점·정제·재작성·과목 생성을 건너뛰고, Master 가 OOS 폴백 1회만 호출하도록 단축 (키워드 미매칭 OOS 호출 11~18회 → 1회).
4. **평가자 비-HITL 기본 OFF / HITL 강제 ON (`작업지시 ⓶`)**: `settings.langgraph_enable_evaluator` 기본값을 `False` 로 변경(지연 −21%·비용 −18%)하고, `enable_hitl=True` 일 때만 평가 리포트 표시를 위해 강제 ON (`LANGGRAPH_ENABLE_EVALUATOR=true` 로 비-HITL 수동 활성화 가능).
5. **단일 과목 생성 1회 통합 + 개인화·티어 토큰 상한 보존 (`작업지시 ⓷`)**: 단일 과목 질의(`len(datasources) == 1`)에서 `generate_subject_answer` 가 개인화 System Message(`build_personalized_system_message`)와 `UserProfile.tier` 기반 토큰 상한(`paid_max_tokens=1500` / `free_max_tokens=600`)으로 최종 답변을 1회 생성하고 `synthesize_final_answer` 는 추가 LLM 호출 없이 통과(지연 −47%·비용 −26%). 복수 과목(2~3과목)은 기존 통합 경로 유지.

#### 남은 선행·선택 과제
- **쿼터 공용화 (`RAG_ENGINE=langgraph` HTTP 공개 전 선행 과제)**: `/agent/chat` 을 운영 공개하기로 결정할 때 `chain.py:45` 검사 + `:80` `daily_used += 1` 을 공용 함수로 분리해 연결해야 함.
- **Cross-Encoder Reranker 치환 (`작업지시 ⓸`, 선택)**: ⓵~⓷ 적용 후 60항목 A/B 재측정 결과를 보고 채점+정제 비용(41%) 추가 절감이 필요할 때 다국어 경량 리랭커(최소 ~0.8GB) 도입 판단.

---

## 6. 실행 명령 참고

```bash
# 1) 전체 단위·통합 테스트
cd backend
.venv/bin/python -m pytest tests/ -q

# 2) DB 기동 및 API 서버 실행
#    ※ /agent/* 엔드포인트는 RAG_ENGINE=langgraph 일 때만 마운트됨 (기본 classic 에서는 404)
docker compose up -d
RAG_ENGINE=langgraph .venv/bin/uvicorn main:app --reload

# 3) X-Ray 그래프 확인 (RAG_ENGINE=langgraph 상태에서만 200, 기본 classic 에서는 404)
curl http://localhost:8000/agent/graph

# 4) 골든셋 건전성 검사(비용 0) & A/B 벤치마크
.venv/bin/python eval/golden_audit.py
.venv/bin/python eval/run_eval.py --engine langgraph --only oos-
.venv/bin/python eval/run_eval.py --engine classic
.venv/bin/python eval/run_eval.py --engine langgraph
# (선택) 비-HITL 에서 평가자까지 켜서 비교할 때:
LANGGRAPH_ENABLE_EVALUATOR=true .venv/bin/python eval/run_eval.py --engine langgraph --only alg-
```
