# 프로젝트 2: CS Tutor MVP — 백엔드

Wikipedia CS 문서 기반 RAG 튜터. 진단 → 커리큘럼 → 튜터 채팅. (프로젝트 1 재생목록 봇은 `../playlist-bot/`)

## 오늘 실행 순서 (약 2시간)

```bash
cd backend
cp .env.example .env            # ANTHROPIC_API_KEY, VOYAGE_API_KEY(또는 EMBED_PROVIDER=local), YOUTUBE_API_KEY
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

## 크레딧 배분 (실측 후 조정)

| 작업 | 예상 |
| --- | --- |
| 진단 문항 생성 (6과목 × 15문항) | ~$3 |
| 튜터 채팅 테스트 100회 | ~$15 (캐싱 적중 시) |
| 여유 | 나머지는 Flutter 연동 중 반복 테스트에 사용 |

임베딩은 Anthropic 크레딧을 쓰지 않는다. Voyage 무료 티어(월 2억 토큰) 또는 로컬 bge-m3로 충당.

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
