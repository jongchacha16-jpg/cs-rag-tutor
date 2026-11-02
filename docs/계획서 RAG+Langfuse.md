# 계획서: LLM RAG 벡터DB 구축 + Langfuse 관측 전환

작성 2026-11-02 · 대상 `/Users/chanjong/LLM_chatbot/llm-projects`
선행 문서: `PRD 동영상 재생목록 봇 & CS RAG 튜터.md`
**이 문서는 PRD의 "LLM" 및 "환경변수(.env)" 절을 대체한다.** PRD는 아직 `ANTHROPIC_API_KEY` / "Claude Fable 5.1" 기준이지만, 코드는 9/18에 이미 OpenAI 호환(Gemini 무료 티어)으로 교체됐다. 두 문서가 충돌하면 이 계획서가 우선한다.

---

## 0. 목표와 스코프

**목표** — 기존 CS 튜터의 RAG 파이프라인(위키 크롤링 → 섹션 청킹 → 임베딩 → pgvector 적재 → 하이브리드 검색 → LLM 생성)을 실제로 구동해 **벡터 DB를 구축**하고, 그 전 과정을 **Langfuse로 추적·검증**한다.

**주 대상: `cs-tutor`.** RAG(검색 증강 생성) 파이프라인을 가진 쪽은 cs-tutor뿐이다. playlist-bot은 태그 벡터 유사도 추천이라 RAG가 아니다.

**부 대상: `playlist-bot`.** `core/llm.py`가 cs-tutor와 **바이트 단위로 동일한 복사본**이므로, cs-tutor에 넣은 계측을 그대로 복사하면 추가 비용이 거의 없다. 두 프로젝트의 LLM 호출을 한 Langfuse 프로젝트에서 같이 보는 것이 이득이라 포함한다 (우선순위는 cs-tutor 완료 후).

**범위 밖** — Flutter 앱 변경, 배포(Railway), 유료 티어/결제. 앱은 기존 Chrome 웹 실행 그대로 둔다.

---

## 1. 현재 코드 실사 (2026-11-02 직접 확인)

### 1.1 구조

```
llm-projects/
├── cs-tutor/            FastAPI, 약 500 LOC   ← RAG 본체
│   ├── core/            config.py, llm.py(123), anthropic.py(사용처 없음·잔존)
│   ├── db/              models.py(Document/Chunk/UserProfile/ChatTurn), postgres.py(init_db)
│   ├── routers/rag.py   /rag/subjects /diagnose /submit /curriculum /chat(SSE) /history
│   ├── services/
│   │   ├── indexing/    wiki_crawler.py(81) embedder.py(19) loader.py(44) subjects.py
│   │   ├── retrieval/   hybrid.py(37)   ← 벡터+FTS RRF 결합
│   │   └── tutor/       chain.py(63) diagnose.py(49) curriculum.py(13) prompts.py
│   └── eval/            run_eval.py + golden_set.json (골든 6문항, 존재 확인)
├── playlist-bot/        FastAPI, 약 450 LOC
│   └── services/        parser.py tagger.py recommender.py embedder.py
├── cs_tutor_app/        Flutter (web)
└── playlist_app/        Flutter (web)
```

### 1.2 RAG 파이프라인 현황 — 코드는 완성, 한 번도 실행된 적 없음

| 단계 | 구현 파일 | 상태 |
|---|---|---|
| 크롤링 | `wiki_crawler.py` — MediaWiki API, 카테고리 depth 2, `== Section ==` 경계 청킹, 3200자(≈800토큰) 상한 | 코드 완성 |
| 임베딩 | `indexing/embedder.py` — `voyage-3`(API) 또는 `bge-m3`(로컬), 둘 다 1024차원 | **provider 미확정** |
| 적재 | `loader.py` → `Chunk.embedding Vector(1024)` | **chunks 0건** |
| 인덱스 | `postgres.py:init_db()` — HNSW(m=16, ef=64) + GIN `to_tsvector('simple')` | 미생성 |
| 검색 | `retrieval/hybrid.py` — 벡터 top 2k + FTS top 2k → RRF `1/(60+rank)` → top k | 미검증 |
| 생성 | `tutor/chain.py` — 출처 블록 + 레벨별 시스템 프롬프트 → SSE 스트리밍 | 미검증 |
| 평가 | `eval/run_eval.py` — `must_include` 포함률 + 출처 첨부율 | 실행 가능 |

### 1.3 LLM 추상화 — 계측 지점이 이미 하나로 모여 있다

`core/llm.py`는 **Anthropic SDK 표면을 흉내낸 수제 httpx 클라이언트**다. 공식 `openai` SDK가 아니다.

- 노출 심볼: `client.messages.create(...)`, `aclient.messages.stream(...)`, `MODEL`, `cached_system()`
- 반환 형태: `.content[0].text`, `.usage.input_tokens / .output_tokens / .cache_read_input_tokens`
- 호출부 6곳: cs-tutor `chain.py`·`diagnose.py`·`curriculum.py` / playlist-bot `tagger.py`·`recommender.py`·`diag.py`
- 스트리밍: `_AsyncStream.__aenter__`/`__aexit__` + `text_stream` 제너레이터, `stream_options:{include_usage:true}`로 usage 수집

### 1.4 블로커 (전부 미해결 상태로 확인됨)

1. **venv가 깨졌다.** 폴더가 `/Users/chanjong/files/llm-projects` → 현재 위치로 이동되면서 콘솔 스크립트 shebang이 옛 경로로 남았다: `#!/Users/chanjong/files/llm-projects/cs-tutor/.venv/bin/python3`. → `.venv/bin/uvicorn`은 `bad interpreter`로 실패. `.venv/bin/python -m uvicorn` 우회 또는 venv 재생성 필요. (`pyvenv.cfg` base = `/opt/anaconda3/bin`)
2. `LLM_API_KEY` 두 프로젝트 모두 **빈 값** (len=0)
3. `EMBED_PROVIDER=local`인데 `sentence-transformers`가 **양쪽 venv 모두 미설치** → 이 상태로 서버를 띄우면 인덱싱·채팅·태그 전 경로가 ImportError
4. Docker 데몬 꺼짐 (pgvector 컨테이너 cs-tutor 5432 / playlist-bot 5433)
5. **`core/llm.py`는 실제 HTTP 요청을 단 한 번도 보낸 적이 없다.** 9/18에 확인된 것은 `import` 성공과 `/health` 200뿐이고, 둘 다 LLM 경로를 지나지 않는다.
6. `VOYAGE_API_KEY`, `YOUTUBE_API_KEY` 빈 값
7. **git 저장소가 아니다** → 클라우드 세션 작업과 `/code-review`의 전제가 성립하지 않는다 (§5 참조)

---

## 2. 설계 결정

### D1. Langfuse 계측은 `core/llm.py` 내부에 넣는다 — openai SDK로 바꾸지 않는다

`from langfuse.openai import OpenAI` 드롭인이 싸 보이지만 이 코드베이스에서는 **비싼 쪽이다.** `core/llm.py`는 Anthropic 표면(`system=` 키워드, `messages.create`, `.content[0].text`)을 흉내내도록 설계됐고 호출부 6곳이 그 형태에 의존한다. openai SDK로 갈아타면 9/18에 이미 치른 import·시그니처 마이그레이션을 전부 다시 해야 하고, `system=`은 openai 인자가 아니라서 호출부가 또 바뀐다.

반대로 `core/llm.py` 내부를 계측하면 **파일 1개 수정 / 호출부 변경 0건**이고, 이 파일은 이미 두 프로젝트 모든 LLM 호출의 단일 통로다.

스팬 경계는 기존 코드에서 그대로 떨어진다:

- **동기 경로**: `_Messages.create` 진입~반환. 입력은 요청 body, 출력은 `d["usage"]`.
- **스트리밍 경로**: `_AsyncStream.__aenter__` → `__aexit__`. usage는 `include_usage` 청크에서 `self._usage`로 들어오고, `chain.py`가 `get_final_message()`를 `async with` **안에서** 호출하므로 `__aexit__` 시점에 usage가 이미 있다. — **이 호출 순서가 설계 전제다. 깨뜨리면 토큰 수가 유실된다.**

### D2. Langfuse SDK 버전은 먼저 핀 → 설치 → 실제 export 심볼 확인 후 코드 작성

Langfuse Python SDK는 메이저 버전 간에 표면이 바뀌었다(데코레이터/컨텍스트 매니저 이름, OTEL 백엔드화). **이 문서에 특정 함수명을 박지 않는다.** 구현 순서:

```bash
# requirements.txt 에 버전 핀 후
.venv/bin/python -c "import langfuse, inspect; print(langfuse.__version__); print(dir(langfuse))"
```

설치된 패키지의 실제 심볼을 읽고 나서 trace/generation API를 쓴다.

### D3. Langfuse 호스팅 — 셀프호스트 우선, 클라우드 무료 티어 대안

| | 장점 | 단점 |
|---|---|---|
| **셀프호스트** (docker compose) | 키 발급 불필요, 데이터 로컬, 이미 Docker 쓰는 구성 | 컨테이너 추가(web+worker+postgres+clickhouse+redis+minio), 메모리 부담 |
| **Langfuse Cloud 무료** | 즉시 시작, 구성 0 | 키 3종 발급, 트레이스가 외부로 나감 |

구현 시점에 결정. 셀프호스트를 고르면 기존 두 `docker-compose.yml`과 포트가 겹치지 않게 별도 compose 파일로 분리한다.

### D4. 임베딩 provider — **Voyage(A안) 권장**

`voyageai`가 이미 양쪽 venv에 설치돼 있어 **추가 설치 0건**, 키 하나만 발급(무료 티어)하면 된다. 로컬 bge-m3는 2GB 다운로드 + CPU 인덱싱이라 20~40분짜리 작업이 훨씬 길어진다.

**순서 제약**: provider는 **인덱싱 실행 전에 확정해야 한다.** 나중에 바꾸면 기존 벡터가 다른 의미 공간의 값이 돼 검색이 망가지고 전체 재인덱싱이다. 현재 `chunks` 0건이라 아직 재작업 비용이 0인 상태 — 지금이 결정 시점.

`EMBED_DIM=1024`는 voyage-3 / bge-m3 공통값이라 둘 사이 전환만 스키마 무변경이다. **Gemini 임베딩은 차원이 달라 불가** (DB 스키마 변경 필요).

---

## 3. 단계별 작업

### Phase 0 — 블로커 해제 (로컬, 사람이 직접)

클라우드 세션은 여기를 **검증할 수 없다**(§5). 아래가 끝나기 전엔 Langfuse 결과를 믿을 수 없다.

```bash
cd /Users/chanjong/LLM_chatbot

# 0-1. git 저장소화 (클라우드 세션·코드리뷰의 전제)
git init && printf '.env\n.venv/\n__pycache__/\n.DS_Store\n*.pyc\nbuild/\n.dart_tool/\n' > .gitignore
git add -A && git commit -m "chore: 기존 llm-projects 스냅샷"
# GitHub 프라이빗 저장소 생성 후 push  (gh repo create --private --source=. --push)

# 0-2. venv 재생성 (shebang 깨짐 해소)
cd llm-projects/cs-tutor && rm -rf .venv && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd ../playlist-bot && rm -rf .venv && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 0-3. 키 입력: 두 .env 에 LLM_API_KEY (https://aistudio.google.com/apikey)
#      D4 채택 시 EMBED_PROVIDER=voyage + VOYAGE_API_KEY (https://dashboard.voyageai.com)

# 0-4. core/llm.py 최초 실전 검증  ← 가장 중요
cd ../playlist-bot && .venv/bin/python diag.py     # 1)oEmbed 2)임베딩 3)LLM 모두 OK 확인
```

**0-4가 게이트다.** `3) LLM`이 OK로 나오지 않으면 Langfuse 작업을 시작할 의미가 없다. 실패 시 의심 지점 두 곳: `stream_options:{include_usage:true}`(Gemini 호환 레이어가 거부할 수 있음)와 모델 id `gemini-2.5-flash`.

### Phase 1 — Langfuse 기반 구축

1. Langfuse 기동 (D3 결정 반영), `LANGFUSE_PUBLIC_KEY`/`SECRET_KEY`/`HOST`를 `.env` + `core/config.py`에 추가 — **키 없으면 계측이 자동 no-op**이 되게 한다(기존 동작 보존, 선택적 의존성).
2. `requirements.txt`에 langfuse 버전 핀 → 설치 → D2대로 실제 심볼 확인.
3. `core/llm.py` 계측 (cs-tutor 먼저):
   - `_Messages.create` 래핑 — model, 입력 메시지, max_tokens, 응답 텍스트, usage
   - `_AsyncStream.__aenter__`/`__aexit__` 래핑 — 스팬 종료는 **반드시 `finally`/`__aexit__`에서**. `stream_answer`는 async generator이고 클라이언트가 중간에 끊으면 예외가 관통하므로, 정상 완료 경로에만 종료를 두면 **스팬이 샌다**.
4. 동작 확인 후 **같은 패치를 playlist-bot `core/llm.py`에 복사** (두 파일은 동일 복사본).

### Phase 2 — RAG 파이프라인 전체 추적

계측이 장식이 되지 않도록 스팬에 실제 payload를 담는다.

- **`hybrid.search`** — query, subject, k, **RRF 융합 전 벡터/FTS 후보 id 목록 각각**, 융합 후 순서, `max(sim)` 대 `settings.min_similarity`(0.35) 비교값. 이 임계값이 `chain.py`의 "유사도가 낮아 일반 지식 위주로 답합니다" 분기를 트리거하는 지점이라 디버깅에서 실제로 보고 싶은 값이다.
- **`embedder.embed`** — provider, input_type(document/query), 텍스트 건수, 차원, 소요 시간.
- **`chain.stream_answer`** — 루트 트레이스. user_id, subject, level, tier, daily_used를 메타로. retrieval → generation이 한 트레이스 안에 부모-자식으로 보여야 한다.
- **`loader.main`(인덱싱)** — 과목별 문서 수 / 청크 수 / 임베딩 배치. 20~40분 작업의 진행을 Langfuse에서 볼 수 있게 한다.

### Phase 3 — 벡터 DB 구축

```bash
cd cs-tutor
open -a Docker && docker compose up -d        # pgvector:pg16
.venv/bin/python -m services.indexing.loader algorithms   # 먼저 1과목만 (약 5분)
#   → chunks 건수, HNSW 인덱스 생성, 검색 품질 확인 후
.venv/bin/python -m services.indexing.loader             # 6과목 전체 (20~40분)
```

1과목을 먼저 돌리는 이유: 40분을 태운 뒤에 설정 문제를 발견하는 것보다 싸다.

### Phase 4 — Langfuse로 검증

1. `/rag/chat` 1건 → 트레이스에 retrieval 스팬과 generation 스팬이 부모-자식으로 붙는지, 출처 6개와 인용 번호가 맞는지.
2. `eval/golden_set.json`(6문항)을 **Langfuse 데이터셋으로 올려** `run_eval.py`를 실험 런으로 연결. `must_include` 포함률과 출처 첨부율을 Langfuse 스코어로 기록 → 프롬프트·top_k·min_similarity를 바꿀 때마다 비교 가능.
3. 토큰·비용 대시보드 확인 (§6의 R1·R2 게이트).

---

## 4. 검증 게이트 (가정이 아니라 확인해야 하는 것들)

각 항목은 "되겠지"로 넘기면 안 되고 실제로 확인한 뒤 통과 표시한다.

| # | 게이트 | 왜 |
|---|---|---|
| G1 | `diag.py`의 `3) LLM` OK | `core/llm.py`의 최초 실전 검증 |
| G2 | **스트리밍 경로에서 usage가 0이 아님** | `stream_options:{include_usage:true}`가 Gemini 호환 레이어에서 무시되면 모든 스트리밍 생성이 토큰 0으로 찍히고, **관측 작업의 목적이 사라진다.** `cache_read_input_tokens`는 `_Usage`에 하드코딩 0 (프롬프트 캐싱 미지원) — 이건 정상 |
| G3 | Langfuse에서 **비용이 0/unknown이 아님** | Langfuse는 모델명+토큰으로 비용을 계산한다. 호환 엔드포인트를 통한 `gemini-2.5-flash`가 가격표와 매칭되지 않을 수 있음 → 커스텀 모델 가격/매칭 패턴 정의 필요 |
| G4 | SSE 중단 시 스팬이 닫힘 | 클라이언트 중도 이탈을 재현해 확인 (curl 중단). 스팬 누수 체크 |
| G5 | 동기 호출이 부모 트레이스에 붙음 | `diagnose.gen_question`·`curriculum.build`·`tagger.auto_tags`·`recommender.explain`은 동기 `httpx.post`이고 FastAPI가 `def` 라우트를 **스레드풀**에서 실행한다. OTEL contextvar는 그 경계를 자동으로 넘지 않아 **고아 트레이스**가 생길 수 있다 |
| G6 | 한국어 질의가 FTS에서 동작 | `to_tsvector('simple', ...)`는 형태소 분석이 없다. 한국어 질문에서 FTS가 사실상 0건이면 하이브리드가 벡터 단독으로 퇴화 — RRF 기여도를 Langfuse에서 직접 보고 판단 |
| G7 | 인덱싱 후 `chunks` 건수 > 0, HNSW 인덱스 존재 | 벡터 DB 구축 자체의 성공 조건 |

---

## 5. AI 에이전트 교차검증 설계

### 5.1 전제 — 하네스 제약 (문서에 명시)

- **git 저장소가 아니면 클라우드 세션도, `/code-review`도 성립하지 않는다.** `/code-review`는 diff 대상이 필요하고 클라우드 세션은 저장소를 전제한다. → Phase 0-1이 선행 필수.
- **`/code-review ultra`는 사용자가 직접 입력해야 하는 과금 명령이다.** 에이전트가 대신 띄울 수 없다. 계획상 "사용자가 `/code-review ultra` 입력" 단계로 적는다.
- git 저장소가 되면 리뷰 에이전트를 **worktree 격리**로 병렬 실행할 수 있다. 그 전에는 리뷰 에이전트를 **읽기 전용(Explore)** 으로만 돌리고, 수정은 메인 세션에서 **직렬로** 적용한다.

### 5.2 리뷰 축 분리 — 같은 질문을 N명에게 주면 같은 답 N개를 받는다

교차검증은 리뷰어들이 **독립적으로 서로 다를 수 있을 때만** 의미가 있다. 축을 나눠 배정한다.

| 리뷰어 | 축 | 중점 |
|---|---|---|
| R1 | **Langfuse 스팬 수명주기 / 컨텍스트 전파** | `__aenter__`/`__aexit__` 쌍, `finally` 누락, 스레드풀 경계 contextvar(G5), 중첩 스팬 부모 연결, flush/shutdown 타이밍 |
| R2 | **RAG 검색 정확성** | RRF 상수 60의 타당성, `k*2` 후보 폭, `to_tsvector('simple')`과 한국어(G6), `min_similarity` 게이트 분기, HNSW `ef_search` 미설정 |
| R3 | **토큰·비용 회계 충실도** | `_Usage` 매핑, `include_usage` 의존(G2), Langfuse 비용 매칭(G3), `free_max_tokens`/`paid_max_tokens` 적용, 일일 쿼터 증가 시점 |
| R4 | **SSE·async 취소 동작** | async generator 중단, `EventSourceResponse` 수명, `httpx.AsyncClient` 누수, `db.commit()`이 스트림 중단 시 건너뛰어지는 문제 |

추가 축(여유 시): 보안 — `.env` 커밋 여부, CORS `allow_origins=["*"]`, `SESSIONS` 전역 dict(진단 세션이 메모리 전역이라 멀티워커에서 깨짐).

### 5.3 진행 방식

1. Phase 1·2 구현이 커밋된 뒤 R1~R4를 **각각 별도 에이전트**로 띄운다(읽기 전용, 축별 프롬프트 고정).
2. 네 결과를 메인 세션에서 **교차 대조** — 서로 모순되는 지적만 따로 모아 재검증한다. 모두가 같은 말을 한 항목은 신뢰도 높음으로 바로 반영.
3. 사용자가 `/code-review ultra` 를 입력해 독립적인 다중 에이전트 리뷰를 한 번 더 통과.
4. 수정은 메인 세션에서 직렬 적용 → G1~G7 재확인.

---

## 6. 리스크

| | 리스크 | 영향 | 대응 |
|---|---|---|---|
| R1 | Gemini 호환 레이어가 `include_usage`를 무시 | 스트리밍 토큰 전부 0 → 관측의 목적 상실 | G2에서 조기 확인. 실패 시 비스트리밍 경로로 usage 보정 또는 Groq/OpenRouter로 `LLM_BASE_URL` 교체 |
| R2 | Langfuse 비용 매칭 실패 | 비용 대시보드 무의미 | 커스텀 모델 가격 등록 |
| R3 | 임베딩 provider를 인덱싱 후 변경 | 전체 재인덱싱(20~40분) | D4를 Phase 3 **전에** 확정 |
| R4 | 한국어 FTS 무력화 | 하이브리드가 벡터 단독으로 퇴화 | G6에서 RRF 기여도 측정 후 판단 (pg_bigm/한국어 사전 도입은 범위 밖, 측정만) |
| R5 | 클라우드 세션이 로컬 Docker/키에 접근 못 함 | 구현은 되지만 검증은 안 됨 | §7 분담대로 — 클라우드는 코드, 로컬은 검증 |
| R6 | `.env`가 git에 올라감 | 키 유출 | Phase 0-1에서 `.gitignore` 먼저. 커밋 전 `git status`로 확인 |

---

## 7. 실행 분담 — 클라우드 세션 / 로컬

밤 작업은 클라우드 세션에서 진행하되, **클라우드가 할 수 없는 일**을 분명히 나눈다.

**클라우드 세션에서 가능** (저장소만 있으면 됨)
- Phase 1·2 코드 작성: `core/llm.py` 계측, `config.py` 설정 추가, `hybrid.py`/`chain.py`/`loader.py` 스팬 삽입
- `requirements.txt` 버전 핀, Langfuse compose 파일 작성
- §5.2 R1~R4 교차검증 리뷰 (읽기 전용 정적 분석)
- PRD의 LLM/환경변수 절 갱신

**클라우드에서 불가 — 로컬에서만**
- Phase 0 전부 (venv 재생성, 실제 키 입력, `diag.py`)
- Docker pgvector / Langfuse 기동, Phase 3 인덱싱, Phase 4 Langfuse UI 확인
- G1~G7 게이트 전부 (실제 API 호출과 DB가 필요)

**따라서 오늘 밤 클라우드 작업의 전제**는 Phase 0-1(git init + 프라이빗 저장소 push)이 먼저 끝나 있어야 한다는 것 하나다. 그게 되면 클라우드 세션은 계측 코드와 리뷰까지 밀어둘 수 있고, 키 입력·인덱싱·Langfuse 확인은 내일 로컬에서 한다.

**클라우드 세션에 넘길 때 함께 전달할 것**: 이 문서, §1.4 블로커 목록, "`.env`에 실제 키 없음 → 계측은 키 없을 때 no-op으로 설계" 조건, "`openai` SDK로 갈아타지 말 것(D1)" 제약.
