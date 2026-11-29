"""PostgreSQL RAG 데이터 액세스 계층 (Repository 패턴).

기존 `hybrid.py`, `glossary/lookup.py`, `tutor/chain.py` 에 흩어져 있던 raw SQL 과
ORM 쿼리를 도메인별 Repository 로 일원화한다.

주의:
- SQL 문구(`VEC_SQL`, `FTS_SQL`, `SEM_SQL`, `CONCEPTS_OK_SQL`, `CONCEPTS_EMBED_MODELS_SQL`)는
  기존 테스트(`test_rag_observability.py`, `test_glossary.py`)와 PG 인덱스(`chunks_embedding_hnsw`,
  `chunks_fts_en`)를 그대로 유지한다.
- 모든 메서드는 호출자가 넘긴 `db: Session` 을 사용하므로, 단일 요청 흐름(`get_db`)과
  LangGraph 병렬 워커(`session_scope`) 모두에서 안전하게 재사용할 수 있다.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from db.models import ChatTurn, UserProfile

# =============================================================================
# Raw SQL 상수 (PostgreSQL pgvector HNSW + English GIN FTS + Concepts)
# =============================================================================

VEC_SQL = text("""
SELECT c.id, c.section_path, c.content, d.title, d.url,
       1 - (c.embedding <=> CAST(:q AS vector)) AS score
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.subject = :subject
ORDER BY c.embedding <=> CAST(:q AS vector) LIMIT :k
""")

FTS_SQL = text("""
SELECT c.id, c.section_path, c.content, d.title, d.url,
       ts_rank(to_tsvector('english', c.content), to_tsquery('english', :q)) AS score
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.subject = :subject AND to_tsvector('english', c.content) @@ to_tsquery('english', :q)
ORDER BY score DESC LIMIT :k
""")

SEM_SQL = text("""
SELECT en_title, ko_title, 1 - (embedding <=> CAST(:q AS vector)) AS score
FROM concepts WHERE status = 'ok'
ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k
""")

CONCEPTS_OK_SQL = text(
    "SELECT en_title, ko_title, aliases FROM concepts WHERE status='ok'"
)

CONCEPTS_EMBED_MODELS_SQL = text(
    "SELECT DISTINCT embed_model FROM concepts WHERE status='ok'"
)


# =============================================================================
# 1. ChunkRepository — pgvector 코사인 검색 + English GIN FTS
# =============================================================================

class ChunkRepository:
    """과목별 청크 벡터·어휘 검색 및 코퍼스 통계 조회."""

    @staticmethod
    def vector_search(
        db: Session,
        query_vec: list[float],
        subject: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        rows = db.execute(
            VEC_SQL,
            {"q": str(query_vec), "subject": subject, "k": limit},
        ).mappings().all()
        return [dict(r) for r in rows]

    @staticmethod
    def fts_search(
        db: Session,
        tsquery: str,
        subject: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not tsquery:
            return []
        rows = db.execute(
            FTS_SQL,
            {"q": tsquery, "subject": subject, "k": limit},
        ).mappings().all()
        return [dict(r) for r in rows]

    @staticmethod
    def count_stats(db: Session) -> dict[str, int]:
        docs = db.execute(text("SELECT count(*) FROM documents")).scalar() or 0
        chunks = db.execute(text("SELECT count(*) FROM chunks")).scalar() or 0
        concepts = db.execute(
            text("SELECT count(*) FROM concepts WHERE status='ok'")
        ).scalar() or 0
        return {"documents": int(docs), "chunks": int(chunks), "concepts": int(concepts)}


# =============================================================================
# 2. ConceptRepository — 한국어↔영문 CS 용어사전 조회
# =============================================================================

class ConceptRepository:
    """용어사전 개념 카드 및 의미 유사도 검색."""

    @staticmethod
    def load_ok_concepts(db: Session) -> list[tuple[Any, ...]]:
        return list(db.execute(CONCEPTS_OK_SQL).all())

    @staticmethod
    def distinct_embed_models(db: Session) -> set[str]:
        return {m for (m,) in db.execute(CONCEPTS_EMBED_MODELS_SQL) if m}

    @staticmethod
    def semantic_search(
        db: Session,
        query_vec: list[float],
        k: int = 3,
    ) -> list[dict[str, Any]]:
        rows = db.execute(
            SEM_SQL,
            {"q": str(query_vec), "k": k},
        ).mappings().all()
        return [dict(r) for r in rows]


# =============================================================================
# 3. ProfileRepository — 사용자 티어·과목별 수준·7단계 진단 메타데이터 영속화
# =============================================================================

class ProfileRepository:
    """사용자 프로필 및 7단계 진단 결과(`profile_meta`) 관리."""

    @staticmethod
    def get_or_create(db: Session, user_id: str) -> UserProfile:
        p = db.get(UserProfile, user_id)
        if not p:
            p = UserProfile(user_id=user_id, levels={}, profile_meta={})
            db.add(p)
            db.commit()
        if p.daily_reset and datetime.utcnow() - p.daily_reset > timedelta(days=1):
            p.daily_used = 0
            p.daily_reset = datetime.utcnow()
            db.commit()
        return p

    @staticmethod
    def get_tier(db: Session, user_id: str) -> str:
        """사용자의 과금 티어(`free` | `paid`)를 읽기 전용으로 조회한다."""
        p = db.get(UserProfile, user_id)
        tier = getattr(p, "tier", None) if p else None
        return "paid" if tier == "paid" else "free"

    @staticmethod
    def get_diagnosis(db: Session, user_id: str) -> dict[str, Any] | None:
        p = db.get(UserProfile, user_id)
        if not p or not getattr(p, "profile_meta", None):
            return None
        meta = dict(p.profile_meta)
        return meta if meta.get("remember_profile") else None

    @staticmethod
    def save_diagnosis(
        db: Session,
        user_id: str,
        profile_dict: dict[str, Any],
        subject: str | None = None,
    ) -> UserProfile:
        p = ProfileRepository.get_or_create(db, user_id)
        meta = dict(p.profile_meta or {})
        meta.update(profile_dict)
        p.profile_meta = meta
        tier = profile_dict.get("level_tier")
        if subject and tier:
            levels = dict(p.levels or {})
            levels[subject] = tier
            p.levels = levels
        db.commit()
        return p

    @staticmethod
    def increment_usage(db: Session, user_id: str) -> UserProfile:
        p = ProfileRepository.get_or_create(db, user_id)
        p.daily_used = (p.daily_used or 0) + 1
        db.commit()
        return p


# =============================================================================
# 4. ChatHistoryRepository — 대화 이력 조회 및 저장
# =============================================================================

class ChatHistoryRepository:
    """사용자·과목별 대화 히스토리 저장 및 최근 턴 조회."""

    @staticmethod
    def recent_turns(
        db: Session,
        user_id: str,
        subject: str,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        turns = (
            db.query(ChatTurn)
            .filter_by(user_id=user_id, subject=subject)
            .order_by(ChatTurn.id.desc())
            .limit(limit)
            .all()
        )[::-1]
        return [{"role": t.role, "content": t.content, "sources": t.sources} for t in turns]

    @staticmethod
    def list_turns(
        db: Session,
        user_id: str,
        subject: str,
    ) -> list[dict[str, Any]]:
        turns = (
            db.query(ChatTurn)
            .filter_by(user_id=user_id, subject=subject)
            .order_by(ChatTurn.id)
            .all()
        )
        return [{"role": t.role, "content": t.content, "sources": t.sources} for t in turns]

    @staticmethod
    def save_turn(
        db: Session,
        user_id: str,
        subject: str,
        question: str,
        answer: str,
        sources: list[dict[str, Any]] | None = None,
    ) -> None:
        db.add(ChatTurn(user_id=user_id, subject=subject, role="user", content=question))
        db.add(
            ChatTurn(
                user_id=user_id,
                subject=subject,
                role="assistant",
                content=answer,
                sources=sources or [],
            )
        )
        db.commit()
