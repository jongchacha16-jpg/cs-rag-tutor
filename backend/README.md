# 프로젝트 2: CS Tutor MVP — 백엔드

Wikipedia CS 문서 기반 RAG 튜터. 진단 → 커리큘럼 → 튜터 채팅. (프로젝트 1 재생목록 봇은 `../playlist-bot/`)

> **이 문서는 2026-09-18 MVP 당일 계획서다 (2026-12-06 확인).** 아래 절차와 크레딧 추정은
> 그날의 전제이고, 그 뒤 LLM 이 OpenAI 호환으로 교체되는 등 전제가 바뀌었다.
> **현재 재현 절차는 [`../PORTFOLIO.md`](../PORTFOLIO.md) 「실행 / 재현」, 현재 설정값과
> 그 근거는 [`../docs/운영기록.md`](../docs/운영기록.md) 「현재 상태」를 본다.**
> 환경변수의 정본은 항상 `.env.example` 이다 — 이 파일에 키 목록을 다시 적지 않는다.

## 실행 순서 (2026-09-18 작성)

```bash
cd backend
cp .env.example .env            # 필요한 키는 .env.example 주석을 본다 (지금은 LLM_API_KEY 기준)
docker compose up -d            # pgvector Postgres
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# (EMBED_PROVIDER=local이면) pip install sentence-transformers

# 1) 인덱싱: 과목 하나로 먼저 확인 (약 5분), 이후 전체
python -m services.indexing.loader algorithms
python -m services.indexing.loader              # 6과목 전체, 20~40분

# 2) 서버
uvicorn main:app --reload
```

## 흐름 확인 (curl)

```bash
# 진단 시작 → 5문항
curl -X POST localhost:8000/rag/diagnose -H 'content-type: application/json' -d '{"user_id":"u1","subject":"algorithms"}'
curl -X POST localhost:8000/rag/submit   -H 'content-type: application/json' -d '{"user_id":"u1","choice":0}'
# 커리큘럼
curl -X POST localhost:8000/rag/curriculum -H 'content-type: application/json' -d '{"user_id":"u1","subject":"algorithms"}'
# 튜터 채팅 (SSE 스트리밍)
curl -N -X POST localhost:8000/rag/chat -H 'content-type: application/json' -d '{"user_id":"u1","subject":"algorithms","question":"퀵정렬이 왜 평균 n log n이야?"}'
# 품질 평가
python eval/run_eval.py
```

## 크레딧 배분 (2026-09-18 추정 — 실측과 다르다)

| 작업 | 당시 예상 | 실제 |
| --- | --- | --- |
| 진단 문항 생성 (6과목 × 15문항) | ~$3 | — |
| 튜터 채팅 테스트 100회 | ~$15 (캐싱 적중 시) | — |
| **프로젝트 전체 누적** | — | **약 $0.68** (2026-11-29) |

**Anthropic 크레딧은 쓰지 않았다.** 2026-09-18 에 OpenAI 호환(`gpt-4.1-mini`)으로 교체했고
임베딩도 Voyage 가 아니라 OpenAI `text-embedding-3-small`(코퍼스) / `3-large`(용어사전)다.
전체 재인덱싱이 $0.017 / 4분이라 추정보다 두 자릿수 싸게 끝났다 —
근거는 `../docs/운영기록.md` 11-12 · 11-13 절.

## SSE 이벤트 (Flutter 클라이언트용)

| event | data |
| --- | --- |
| sources | `[{n,title,url,section}]` — 답변 전에 먼저 도착 |
| notice | 유사도 낮음 안내 문자열 |
| token | 텍스트 조각 |
| done | `{input_tokens, cache_read, output_tokens}` — cache_read가 0이면 캐싱 미적중 |
| error | 무료 한도 초과 등 |

## Railway 배포

1. GitHub에 push → Railway "Deploy from repo", 루트를 `backend/`로
2. Variables에 `.env` 항목 등록, `DATABASE_URL`은 Supabase의 `postgresql+psycopg://…` 형식
3. Supabase SQL Editor에서 `create extension vector;` 한 번 실행

## 다음 단계

- Flutter: 진단 → 채팅 단일 화면 (SSE는 `http` 패키지의 `StreamedResponse`로 파싱)
- 진단 세션 `SESSIONS` 딕셔너리 → Redis
- 유료 티어 전환은 `user_profiles.tier` 컬럼만 바꾸면 동작
