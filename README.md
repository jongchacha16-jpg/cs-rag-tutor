# CS RAG 튜터

[![CI](https://github.com/jongchacha16-jpg/cs-rag-tutor/actions/workflows/ci.yml/badge.svg)](https://github.com/jongchacha16-jpg/cs-rag-tutor/actions/workflows/ci.yml)

위키백과 CS 문서를 벡터 DB로 인덱싱하고, 하이브리드 검색(pgvector + Postgres
full-text, RRF 결합)으로 근거를 찾아 **출처를 인용하며** 답하는 CS 학습 튜터.
한국어 질의를 영문 코퍼스에 잇는 용어사전 계층과 Langfuse 관측을 포함한다.
적응형 레벨 진단과 4주 커리큘럼 생성도 있다.

```
backend/   FastAPI + pgvector  (RAG 파이프라인 본체)
app/       Flutter (web)
docs/      운영기록(비용·시간·실패 기록) · 계획서 · archive/ · langgraph/
```

## 현재 상태 (2026-11-20)

| | 값 |
|---|---|
| 코퍼스 | **206 문서 / 3,310 청크** (6과목) |
| 용어사전 | **200 개념 / 한국어 표기 1,200개** |
| 종단 검색 Recall@5 | **0.903** (용어사전 OFF 0.694) |
| 골든셋 종합 | **0.900** (60항목, 과목당 실질 9 균등) · 근거 첨부 60/60 |
| | ↑ 과목별로는 **algorithms 0.600 / architecture 0.800 / 나머지 네 과목 1.000** 이다. 종합 하나로는 이 편차가 안 보인다 |
| 범위 밖 질의 기각 | 10/10 (용어사전) · 14/14 (유사도 게이트) |
| 테스트 | 123개 |
| 누적 API 비용 | 약 $0.68 |

`gpt-4.1-mini` + `text-embedding-3-small`(코퍼스) / `text-embedding-3-large`(용어사전).
전체 재구축은 약 **$0.017 / 4분**.

측정값과 그 근거, 실패 기록은 전부 [`docs/운영기록.md`](docs/운영기록.md)에 있다.
맨 앞에 「현재 상태」 절이 있고 그 아래는 날짜순 로그다.

### 문서 지도 — 읽는 순서

| 목적 | 문서 |
| --- | --- |
| **지금 상태만 알고 싶다** | [`docs/운영기록.md`](docs/운영기록.md) 의 **「현재 상태」 절** — 그 아래 날짜순 로그는 과거 기록이다 |
| 왜 그렇게 만들었나 (서술형) | [`PORTFOLIO.md`](PORTFOLIO.md) |
| 특정 결정의 근거·실패 기록 | `docs/운영기록.md` 의 해당 날짜 절 |
| 게이트 현황, 계획이 틀린 지점 | [`docs/계획서 RAG+Langfuse.md`](docs/계획서%20RAG+Langfuse.md) |
| DB 가 비어 보인다 | [`docs/도커_컨테이너_운영.md`](docs/도커_컨테이너_운영.md) |
| RAG 개념 학습 | `docs/RAG_아키텍처_가이드.md` |
| 역할이 끝난 문서 | [`docs/archive/`](docs/archive/README.md) — **현재 코드와 다르다** |
| 다른 세션의 LangGraph 설계 | [`docs/langgraph/`](docs/langgraph/README.md) — **운영 경로 아님** |

운영기록은 1,900줄이 넘지만 **맨 앞 절만 현재 상태**이고 그 아래는 날짜순 로그다.
값이 바뀌면 맨 앞 절을 갱신하고 로그에 근거를 덧붙인다.

**위 수치를 읽을 때의 전제** — 항목당 1회 실행이라 실행 간 1~3건이 뒤집힌다
(검색은 결정적, 생성이 비결정적). 그래서 **차이가 1~3건 이내면 개선이라고 부르지
않는다.** 평가셋은 2026-11-27 에 30 → 60항목으로 늘리고 과목당 실질 9개로 균등화했다 —
이전 분포(algorithms 8 / software 3)에서는 network·architecture·software 가 사실상
측정되지 않았고, 종합 0.900 이 **algorithms 0.600 을 네 과목의 1.000 으로 가리고 있었다.**
항목 건전성은 `eval/golden_audit.py` 가 검사한다(비용 0) — `arch-cache-miss` 는 기대 답이
코퍼스에 없어 `_결함` 으로 기록하고 아키텍처 비교에서 제외한다. 항목당 1회 실행이라 실행 간 1~3건이 뒤집힌다(검색은 결정적, 생성이
비결정적). 자세한 목록은 운영기록의 「평가셋의 한계」 절.

## 이 프로젝트에서 측정으로 뒤집힌 것들

- **카테고리 순회로는 CS 교과 개념을 모을 수 없다.** `Quicksort`·`Hash table`·`Stack`이
  코퍼스에 없고 `2010 flash crash`·`Andy Lomas`(예술가)가 들어 있었다. gold 개념
  커버리지 4/44 → 손으로 고른 개념 시드로 바꿔 44/44
- **어휘 검색(FTS)이 한 번도 기여한 적이 없었다.** `plainto_tsquery`가 모든 토큰을
  AND로 묶어 한국어는 물론 **영어 질문에서도** 0건이었다
- **한국어 질의는 번역 API도 LLM도 필요 없다.** 위키백과 언어간 링크(`langlinks`)가
  무료로 정확한 ko↔en 대응을 준다 (구축 $0.0006 / 38초)
- **확장 질의로 원문을 치환하면 안 된다.** 원문이 맞힌 정답을 밀어내 서술형 순증이
  0이었다 → 원문을 별도 다리로 남기고 질의별 선융합
- **임베딩 모델은 공간마다 다르게 쓴다.** 용어사전(200건)은 3-large, 코퍼스(3,310청크)는
  3-small. 두 벡터 공간이 서로 비교되지 않으므로 재인덱싱이 불필요하다

## 시작하기

```bash
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env     # LLM_API_KEY, LANGFUSE_* 입력 (EMBED_PROVIDER=openai)
docker compose up -d db                                   # pgvector :5432
.venv/bin/python -m services.indexing.loader              # 6과목 인덱싱 (약 4분)
.venv/bin/python -c "from db.postgres import SessionLocal; \
  from services.glossary.builder import build; print(build(SessionLocal()))"   # 용어사전
.venv/bin/python -m uvicorn main:app --port 8000
```

`docker-compose.yml`에 `name: cs-tutor`가 박혀 있다. Compose는 기본적으로 실행
디렉터리 이름을 프로젝트명으로 쓰고 그것을 볼륨 이름에 붙이므로, 이름을 고정하지
않으면 다른 위치에서 띄울 때 **다른 DB**가 생긴다(실제로 두 개가 생겼고, 데이터가
사라진 것으로 오진했다). 컨테이너·볼륨 현황과 진단 순서는
[`docs/도커_컨테이너_운영.md`](docs/도커_컨테이너_운영.md)에 있다.

## 평가

```bash
.venv/bin/python eval/run_eval.py              # 골든셋 60항목 (출처/키워드/범위 밖)
.venv/bin/python eval/golden_audit.py          # 골든셋 건전성 검사 (비용 0, exit 1 이면 결함)
.venv/bin/python eval/glossary_eval.py --sweep # 용어사전 라우팅 + τ 스윕
.venv/bin/python eval/retrieval_eval.py        # 확장 전후 종단 Recall@5
.venv/bin/python -m pytest -q                  # 123개
```

테스트는 **DB 도 API 키도 쓰지 않는다** — `backend/conftest.py` 가 `core.config` import
전에 더미 `DATABASE_URL` 을 넣고 `LANGFUSE_*` 를 비운다. 그래서 GitHub Actions 에서
서비스 컨테이너 없이 돌고, **테스트가 실제 Langfuse 프로젝트로 트레이스를 보내지도 않는다.**
워크플로는 `.github/workflows/ci.yml` 이고 `.env` 가 추적되는지도 함께 검사한다.

주요 엔드포인트: `/rag/subjects` `/rag/diagnose` `/rag/curriculum` `/rag/chat`(SSE) `/rag/history`
