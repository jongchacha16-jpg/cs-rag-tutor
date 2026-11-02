# CS RAG 튜터

위키백과 CS 문서를 벡터 DB로 인덱싱하고, 하이브리드 검색(pgvector + Postgres full-text, RRF 결합)으로 근거를 찾아 출처를 인용하며 답하는 CS 학습 튜터. 적응형 레벨 진단과 4주 커리큘럼 생성을 포함한다.

```
backend/   FastAPI + pgvector  (RAG 파이프라인 본체)
app/       Flutter (web)
docs/      PRD, RAG+Langfuse 전환 계획서
```

## 현재 상태

- RAG 파이프라인은 **코드 완성, 미실행** (`chunks` 0건). 벡터 DB 구축이 다음 단계.
- LLM은 `backend/core/llm.py` — OpenAI 호환 엔드포인트(기본 Gemini 무료 티어). `core/anthropic.py`는 하위 호환용 잔존이며 호출부 없음.
- 진행 중 작업: Langfuse 관측 도입 → `docs/계획서 RAG+Langfuse.md`

## 시작하기

```bash
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env     # LLM_API_KEY, EMBED_PROVIDER, VOYAGE_API_KEY 입력
docker compose up -d                                  # pgvector :5432
.venv/bin/python -m services.indexing.loader algorithms   # 1과목 인덱싱 (약 5분)
.venv/bin/python -m uvicorn main:app --port 8000
```

주요 엔드포인트: `/rag/subjects` `/rag/diagnose` `/rag/curriculum` `/rag/chat`(SSE) `/rag/history`
