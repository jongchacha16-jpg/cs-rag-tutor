# 계획서: LLM RAG 벡터DB 구축 + Langfuse 관측 전환

작성 2026-11-02 · 개정 2026-11-03
대상 저장소: `~/cs-rag-tutor` (github.com/jongchacha16-jpg/cs-rag-tutor, private)
부 대상: `~/playlist-bot` (github.com/jongchacha16-jpg/playlist-bot, private)
선행 문서: `docs/archive/PRD.md` (보관됨 — 제품 방향이 바뀌기 전 버전)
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

저장소 구조는 `backend/` + `app/` + `docs/` 이고, 아래는 `backend/` 내부다.

```
cs-rag-tutor/backend/    FastAPI, 약 500 LOC   ← RAG 본체
├── core/            config.py, llm.py(123), anthropic.py(사용처 없음·잔존)
├── db/              models.py(Document/Chunk/UserProfile/ChatTurn), postgres.py(init_db)
├── routers/rag.py   /rag/subjects /diagnose /submit /curriculum /chat(SSE) /history
├── services/
│   ├── indexing/    wiki_crawler.py(81) embedder.py(19) loader.py(44) subjects.py
│   ├── retrieval/   hybrid.py(37)   ← 벡터+FTS RRF 결합
│   └── tutor/       chain.py(63) diagnose.py(49) curriculum.py(13) prompts.py
└── eval/            run_eval.py + golden_set.json (골든 6문항, 존재 확인)

playlist-bot/backend/    FastAPI, 약 450 LOC
└── services/        parser.py tagger.py recommender.py embedder.py
```

### 1.2 RAG 파이프라인 현황 — 코드는 완성, 한 번도 실행된 적 없음

| 단계 | 구현 파일 | 상태 |
|---|---|---|
| 크롤링 | `wiki_crawler.py` — MediaWiki API, 카테고리 depth 2, `== Section ==` 경계 청킹, 3200자(≈800토큰) 상한 | 코드 완성 |
| 임베딩 | `indexing/embedder.py` — `voyage-3`(API) 또는 `bge-m3`(로컬), 둘 다 1024차원 | **voyage 확정** (D4) |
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

### 1.4 블로커 (2026-11-03 기준)

**해소됨**
1. ~~git 저장소 아님~~ → 제품별 프라이빗 저장소 2개 생성·푸시 완료 (`cs-rag-tutor`, `playlist-bot`).
2. ~~venv shebang 깨짐~~ → 새 저장소에는 `.venv`를 복사하지 않았다. 각 `backend/`에서 **새로 만들어 쓴다** (Phase 0-2).
3. ~~임베딩 provider 미확정~~ → **Voyage 확정** (D4).
4. ~~LLM 공급자 미확정~~ → **OpenAI 확정** (D1 보강). `.env`·`core/config.py` 기본값 반영 완료.

**남음**
5. `LLM_API_KEY` 두 저장소 모두 **빈 값** — OpenAI 키 필요
6. `VOYAGE_API_KEY` 두 저장소 모두 **빈 값** — Voyage 키 필요
7. `LLM_MODEL=gpt-4o-mini`는 **미검증 기본값.** 계정에서 쓸 수 있는 모델인지 확인 후 조정:
   `curl https://api.openai.com/v1/models -H "Authorization: Bearer $LLM_API_KEY"`
8. Docker 데몬 꺼짐 (pgvector — cs-rag-tutor 5432 / playlist-bot 5433)
9. **`core/llm.py`는 실제 HTTP 요청을 단 한 번도 보낸 적이 없다.** 9/18에 확인된 것은 `import` 성공과 `/health` 200뿐이고, 둘 다 LLM 경로를 지나지 않는다.
10. `YOUTUBE_API_KEY` 빈 값 (playlist-bot의 YouTube 메타데이터 보강용, RAG와 무관)

## 2. 설계 결정

### D1. Langfuse 계측은 `core/llm.py` 내부에 넣는다 — openai SDK로 바꾸지 않는다

`from langfuse.openai import OpenAI` 드롭인이 싸 보이지만 이 코드베이스에서는 **비싼 쪽이다.** `core/llm.py`는 Anthropic 표면(`system=` 키워드, `messages.create`, `.content[0].text`)을 흉내내도록 설계됐고 호출부 6곳이 그 형태에 의존한다. openai SDK로 갈아타면 9/18에 이미 치른 import·시그니처 마이그레이션을 전부 다시 해야 하고, `system=`은 openai 인자가 아니라서 호출부가 또 바뀐다.

반대로 `core/llm.py` 내부를 계측하면 **파일 1개 수정 / 호출부 변경 0건**이고, 이 파일은 이미 각 프로젝트 모든 LLM 호출의 단일 통로다. (단, 두 저장소에 **동일 사본 2개**가 있으므로 패치는 한 번 만들고 복사한다.)

**2026-11-03 보강 — OpenAI API를 쓰기로 했지만 이 결정은 그대로다.** `core/llm.py`는 이미 OpenAI 호환 규격(`/chat/completions`, `Authorization: Bearer`, `stream_options`)으로 요청하므로, OpenAI 정식 엔드포인트 전환은 `.env`의 `LLM_BASE_URL`·`LLM_MODEL`·`LLM_API_KEY` 교체로 끝난다 — **코드 변경 0건.** "OpenAI를 쓰려면 openai SDK가 필요하다"는 전제가 성립하지 않는다.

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

### D3. Langfuse 호스팅 — **Langfuse Cloud 무료(Hobby) 확정**

2026-11-12 결정. 셀프호스트는 컨테이너가 6개(web, worker, postgres, clickhouse, redis, minio) 더 필요하고 이미 pgvector 2개를 돌리는 로컬 환경에 ClickHouse 부담이 크다. 나중에 옮기려면 `LANGFUSE_BASE_URL` 한 줄 교체로 끝난다(C4b — 코드는 host-agnostic).

필요한 환경변수 3개 (키 2개는 Project Settings → API Keys 에서 발급, 세 번째는 가입 리전):

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://us.cloud.langfuse.com   # Hobby 는 US 또는 EU
```

**변수명**: 현행 공식 이름은 `LANGFUSE_BASE_URL` 이다. SDK가 `LANGFUSE_BASE_URL or LANGFUSE_HOST` 순으로 읽어 구 이름도 동작하지만 새 이름을 쓴다.

**Hobby 플랜 한도** (공식 pricing 기준):

| 항목 | 값 |
|---|---|
| 포함 사용량 | 월 **50,000 units** |
| unit 정의 | trace / observation / score **각각 1 unit** |
| 데이터 열람 | **30일** (삭제가 아니라 조회 범위 제한) |
| 사용자 | 2명 · 전송 1,000 req/min |

**→ 인덱싱 계측 방침 (중요).** unit이 observation 단위로 계산되는데 cs-tutor 인덱싱은 청크가 1만~3만 개다. **청크당 스팬을 만들면 그것만으로 월 한도를 소진한다.** 따라서:

- 청크 단위 스팬을 만들지 않는다
- **임베딩 배치 단위**(`embedder.py` 가 100개씩 호출) 또는 **문서 단위**로 묶는다
- 과목당 1 span + 집계 속성(문서 수·청크 수·토큰·소요시간)
- 세밀한 수치는 Langfuse가 아니라 `docs/운영기록.md` 에 누적한다

**30일 열람 제한의 함의**: 트레이스는 30일 뒤 조회할 수 없다. 따라서 **저장소에 커밋하는 `docs/운영기록.md` 가 유일한 영속 기록**이다 — 실행마다 날짜·작업·토큰·추정비용·소요시간을 남긴다.

`/rag/chat` 은 요청당 트레이스 1 + 스팬 수 개 수준이라 한도에 여유가 있다. 한도 압박은 인덱싱 한 곳뿐이다.

### D4. 임베딩 provider — **Voyage voyage-3 확정**

`voyageai`가 이미 `requirements.txt`에 있어 **코드 추가 0줄**이고, 무료 티어라 인덱싱 토큰 비용이 들지 않는다. `EMBED_DIM = 1024`는 voyage-3 / bge-m3 공통값이라 스키마 변경도 없다.

검토했으나 택하지 않은 대안:

| | 왜 가능했는가 | 왜 택하지 않았는가 |
|---|---|---|
| OpenAI 임베딩 | `text-embedding-3-small` + `dimensions: 1024` → `Vector(1024)`에 그대로 맞는다. (공식 SDK: *"Only supported in `text-embedding-3` and later models"*) 키 1개로 통일 가능 | 인덱싱 토큰이 과금 대상. Voyage 무료 티어가 비용 0 |
| 로컬 bge-m3 | 키 불필요·무제한 | 모델 약 2GB 다운로드, CPU 임베딩으로 인덱싱이 훨씬 느림 |

**순서 제약 (그대로 유효)**: provider는 **인덱싱 실행 전에 확정해야 한다.** 인덱싱 후 바꾸면 기존 벡터가 다른 의미 공간의 값이 되어 검색이 망가지고 전체 재인덱싱이다. 같은 1024차원이어도 모델이 다르면 호환되지 않는다. 현재 `chunks` 0건이라 재작업 비용이 0인 상태다.

## 3. 단계별 작업

### Phase 0 — 블로커 해제 (로컬, 사람이 직접)

클라우드 세션은 여기를 **검증할 수 없다**(§7). 아래가 끝나기 전엔 Langfuse 결과를 믿을 수 없다.

```bash
# 0-1. venv 생성 (새 저장소에는 .venv 가 없다)
cd ~/cs-rag-tutor/backend && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd ~/playlist-bot/backend && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 0-2. 키 입력 — 두 backend/.env 에 각각
#   LLM_API_KEY=sk-...        https://platform.openai.com/api-keys
#   VOYAGE_API_KEY=pa-...     https://dashboard.voyageai.com
#   (LLM_BASE_URL·EMBED_PROVIDER 는 이미 OpenAI·voyage 로 설정돼 있다)

# 0-3. 모델 id 확인 — 기본값 gpt-4o-mini 가 계정에서 유효한지
curl -s https://api.openai.com/v1/models -H "Authorization: Bearer $LLM_API_KEY" | head -40

# 0-4. core/llm.py 최초 실전 검증  ← 가장 중요
cd ~/playlist-bot/backend && .venv/bin/python diag.py   # 1)oEmbed 2)임베딩 3)LLM 모두 OK 확인
```

**0-4가 게이트다.** `3) LLM`이 OK로 나오지 않으면 Langfuse 작업을 시작할 의미가 없다. 실패 시 의심 지점은 모델 id(0-3)와 키 권한이다. (Gemini 때 걱정했던 `stream_options` 호환 문제는 OpenAI 본가에서는 해당되지 않는다 — G2 참조.)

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
cd ~/cs-rag-tutor/backend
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
| G2 | **스트리밍 경로에서 usage가 0이 아님** | 스트리밍 응답은 기본적으로 토큰 수를 주지 않아 `stream_options:{include_usage:true}`로 요청해야 한다(`llm.py:35`). 무시되면 `self._usage`가 `None`으로 남아 `_Usage`가 0/0을 반환하고, **에러 없이 조용히** 모든 스트리밍 생성이 토큰 0으로 찍힌다. `/rag/chat`이 스트리밍 전용이므로 RAG 본체가 전부 해당된다.<br>**2026-11-03: 위험 등급 하향** — OpenAI 본가 기능이라 무시될 가능성이 낮다. 형식적 확인으로 충분. `cache_read_input_tokens`가 `_Usage`에 하드코딩 0인 것은 정상(프롬프트 캐싱 미지원) |
| G3 | Langfuse에서 **비용이 0/unknown이 아님** | Langfuse는 비용을 API에서 받지 않고 `모델명 → 단가` 조회 후 토큰에 곱해 계산한다. 모델명 매칭이 실패하면 **토큰은 맞는데 비용 칸만 0/빈칸**이 된다.<br>**2026-11-03: 위험 등급 하향** — Langfuse 가격표가 OpenAI 모델을 기본 수록하므로 커스텀 가격 등록이 불필요할 가능성이 높다. 다만 `LLM_MODEL`을 최신/비표준 모델로 바꿀 경우 재확인 |
| G4 | SSE 중단 시 스팬이 닫힘 | 클라이언트 중도 이탈을 재현해 확인 (curl 중단). 스팬 누수 체크 |
| G5 | 동기 호출이 부모 트레이스에 붙음 | `diagnose.gen_question`·`curriculum.build`·`tagger.auto_tags`·`recommender.explain`은 동기 `httpx.post`이고 FastAPI가 `def` 라우트를 **스레드풀**에서 실행한다. OTEL contextvar는 그 경계를 자동으로 넘지 않아 **고아 트레이스**가 생길 수 있다 |
| G6 | 한국어 질의가 FTS에서 동작 | `to_tsvector('simple', ...)`는 형태소 분석이 없다. 한국어 질문에서 FTS가 사실상 0건이면 하이브리드가 벡터 단독으로 퇴화 — RRF 기여도를 Langfuse에서 직접 보고 판단 |
| G7 | 인덱싱 후 `chunks` 건수 > 0, HNSW 인덱스 존재 | 벡터 DB 구축 자체의 성공 조건 |

### 게이트 현황 (2026-11-20 갱신)

위 표는 2026-11-12 에 쓴 것이고 그 뒤 바뀐 것이 있다. 상세 근거는 `운영기록.md`.

| # | 상태 | 비고 |
|---|---|---|
| G1 | ✅ | |
| G2 | ✅ | 스트리밍 usage 정상. 다만 `cache_read_input_tokens` 는 **하드코딩 0 이 아니다** — `prompt_tokens_details.cached_tokens` 를 읽는다. 위 표의 설명은 낡았다 |
| G3 | ✅ | Langfuse 가 `gpt-4.1-mini`·`text-embedding-3-*` 단가를 기본 수록. 커스텀 등록 불필요 |
| G4 | ✅ | `__aenter__` 예외 시 AsyncClient 누수를 테스트로 잡아 수정 |
| G5 | ✅ | |
| G6 | ✅ | **원인이 예상과 달랐다.** 형태소 분석이 아니라 `plainto_tsquery` 가 **모든 토큰을 AND** 로 묶는 것이 문제였다 — 한국어뿐 아니라 **영어 질문에서도** 불용어까지 AND 되어 어휘 다리가 사실상 **한 번도 기여한 적이 없었다**. `'english'` 설정 + 라틴 용어 OR 로 해결 |
| G7 | ✅ | 206문서 / 3,310청크 / HNSW 존재 |

**G6 는 통과했지만 당시 전제가 틀렸다.** "한국어 질의를 FTS 로 처리한다"는 영문
코퍼스에서 원리적으로 불가능하다. 실제 해법은 **용어사전으로 질의를 영문 용어로
잇는 것**이었고, 그래서 라틴 용어가 생겨 어휘 다리가 같이 살아났다. 계획서를 쓸 때는
이 경로를 예상하지 못했다.

### 계획서가 예상하지 못한 것들

| 항목 | 계획 당시 전제 | 실제 |
|---|---|---|
| 코퍼스 구성 | 위키 카테고리 순회로 6과목 약 2,000문서 | **카테고리 순회로는 CS 교과 개념을 모을 수 없다.** `Stack`·`Queue`·`BST`·`Heapsort` 가 depth 2 에서 도달 불가이고, 금융·예술·화학 문서가 섞인다 → 손으로 고른 206개 개념 시드 |
| 한국어 질의 | FTS 설정 문제로 봤다 | 임베딩의 교차언어 품질 문제였다 → `langlinks` 용어사전 계층 신설 |
| 임베딩 모델 | 하나를 고르는 문제(D4) | **공간마다 다르게** 쓴다 — 용어사전 3-large(200건) / 코퍼스 3-small(3,310청크) |
| 평가 | 골든셋 6건 + `must_include` | 채점·히스토리·쿼터 **셋 다** 수치를 오염시켰다 → 30항목 + 유형 구분 + 범위 밖 포함으로 재구성 |
| 임계값 | `min_similarity` 0.35 고정값 | 분포 측정으로 0.25. τ 와 **얽혀** 있어 따로 재면 틀린 답이 나온다 |

---

## 5. AI 에이전트 교차검증 설계

### 5.1 전제 — 하네스 제약 (문서에 명시)

- ~~git 저장소가 아니면 클라우드 세션도 `/code-review`도 성립하지 않는다~~ → **해소.** 제품별 프라이빗 저장소 2개가 생성·푸시됐다. 리뷰 대상은 `cs-rag-tutor` 가 주, `playlist-bot` 이 부다.
- **`/code-review ultra`는 사용자가 직접 입력해야 하는 과금 명령이다.** 에이전트가 대신 띄울 수 없다. 계획상 "사용자가 `/code-review ultra` 입력" 단계로 적는다.
- 이제 리뷰 에이전트를 **worktree 격리**로 병렬 실행할 수 있다. 다만 §5.2처럼 축을 나눈 **읽기 전용** 리뷰라면 격리 없이도 안전하고, 수정은 메인 세션에서 **직렬로** 적용한다.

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
| R1 | `include_usage`가 무시됨 | 스트리밍 토큰 전부 0 → 관측의 목적 상실 | G2에서 조기 확인. **OpenAI 전환으로 가능성 낮아짐**. 실패 시 비스트리밍 경로로 usage 보정 |
| R2 | Langfuse 비용 매칭 실패 | 비용 대시보드 무의미 | 커스텀 모델 가격 등록. **OpenAI 전환으로 가능성 낮아짐** |
| R2b | `LLM_MODEL` 기본값이 계정에서 무효 | 모든 LLM 호출 404 | Phase 0-3에서 `/v1/models` 조회로 확인 |
| R3 | 임베딩 provider를 인덱싱 후 변경 | 전체 재인덱싱(20~40분) | D4를 Phase 3 **전에** 확정 |
| R4 | 한국어 FTS 무력화 | 하이브리드가 벡터 단독으로 퇴화 | G6에서 RRF 기여도 측정 후 판단 (pg_bigm/한국어 사전 도입은 범위 밖, 측정만) |
| R5 | 클라우드 세션이 로컬 Docker/키에 접근 못 함 | 구현은 되지만 검증은 안 됨 | §7 분담대로 — 클라우드는 코드, 로컬은 검증 |
| R6 | `.env`가 git에 올라감 | 키 유출 | Phase 0-1에서 `.gitignore` 먼저. 커밋 전 `git status`로 확인 |

---

## 7. 실행 분담 — 클라우드 세션 / 로컬

밤 작업은 클라우드 세션에서 진행하되, **클라우드가 할 수 없는 일**을 분명히 나눈다.

**클라우드 세션에서 가능** (저장소만 있으면 됨)
- Phase 1·2 코드 작성: `backend/core/llm.py` 계측, `config.py` 설정 추가, `hybrid.py`/`chain.py`/`loader.py` 스팬 삽입
- `requirements.txt` 버전 핀, Langfuse compose 파일 작성
- §5.2 R1~R4 교차검증 리뷰 (읽기 전용 정적 분석)
- PRD의 LLM/환경변수 절 갱신

**클라우드에서 불가 — 로컬에서만**
- Phase 0 전부 (venv 재생성, 실제 키 입력, `diag.py`)
- Docker pgvector / Langfuse 기동, Phase 3 인덱싱, Phase 4 Langfuse UI 확인
- G1~G7 게이트 전부 (실제 API 호출과 DB가 필요)

**저장소 준비는 끝났다** (2026-11-03). 클라우드 세션은 계측 코드와 교차검증까지 밀어둘 수 있고, 키 입력·인덱싱·Langfuse 확인은 로컬에서 한다.

**클라우드 세션에 넘길 때 함께 전달할 것**
- 이 문서와 §1.4 블로커 목록
- `.env`에 실제 키 없음 → **Langfuse 키가 없으면 계측이 자동 no-op**이 되도록 설계
- **`openai` SDK로 갈아타지 말 것 (D1).** OpenAI API는 `LLM_BASE_URL` 교체로 이미 쓸 수 있다
- Langfuse SDK는 **버전 핀 → 설치 → 실제 export 심볼 확인 후** 코드 작성 (D2)
- `cs-rag-tutor` 완료 후 `playlist-bot/backend/core/llm.py`에 **동일 패치 복사**
