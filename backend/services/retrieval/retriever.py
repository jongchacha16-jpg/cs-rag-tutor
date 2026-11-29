"""Thread-Safe 과목별 PostgreSQL RAG Retriever 계층.

LangGraph 의 복수 과목 병렬 Fan-out 과 Send 워커가 동시에 PostgreSQL 하이브리드
검색을 실행해도 SQLAlchemy 세션 충돌이 발생하지 않도록, 매 `retrieve()` 호출마다
`session_scope()`(또는 테스트용 `db_factory`)로 독립 세션을 열고 닫는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, ContextManager

from core.config import settings
from db.postgres import session_scope
from services.indexing.subjects import SUBJECT_LABELS
from services.retrieval import hybrid


@dataclass
class RetrievalResult:
    """과목별 하이브리드 검색의 구조화 반환값."""

    subject: str
    query: str
    hits: list[dict[str, Any]] = field(default_factory=list)
    max_sim: float = 0.0
    sources: list[dict[str, Any]] = field(default_factory=list)
    glossary_route: str = "disabled"
    glossary_terms: list[str] = field(default_factory=list)
    glossary_reason: str = ""
    expanded_query: str | None = None
    below_threshold: bool = True


def hits_to_sources(
    hits: list[dict[str, Any]],
    subject: str | None = None,
) -> list[dict[str, Any]]:
    """검색 히트 리스트를 프론트엔드/프롬프트 인용용 sources 리스트로 정규화한다."""
    out: list[dict[str, Any]] = []
    for i, h in enumerate(hits, start=1):
        src: dict[str, Any] = {
            "n": i,
            "title": h.get("title", ""),
            "url": h.get("url", ""),
            "section": h.get("section_path", h.get("section", "")),
        }
        if subject or h.get("subject"):
            src["subject"] = subject or h.get("subject")
        if "sim" in h:
            src["sim"] = round(float(h.get("sim") or 0.0), 4)
        out.append(src)
    return out


def format_hits_context(hits: list[dict[str, Any]]) -> str:
    """검색 히트를 `[1] Title > Section` 형식의 LLM 컨텍스트 문자열로 조립한다."""
    if not hits:
        return "없음"
    return "\n\n".join(
        f"[{i}] {h.get('title', '')} > {h.get('section_path', '')}\n{h.get('content', '')}"
        for i, h in enumerate(hits, start=1)
    )


class SubjectRetriever:
    """단일 CS 과목에 바인딩된 Thread-Safe PostgreSQL 하이브리드 검색기.

    Parameters
    ----------
    subject:
        `SUBJECT_LABELS` 에 등록된 6개 과목 키 중 하나 (`algorithms` ~ `software`).
    db_factory:
        호출 시 SQLAlchemy `Session` 컨텍스트 매니저를 돌려주는 팩토리.
        기본값은 `db.postgres.session_scope`.
    search_fn:
        테스트/주입용 검색 함수. 기본값은 `hybrid.search_with_meta`.
    """

    def __init__(
        self,
        subject: str,
        db_factory: Callable[[], ContextManager[Any]] | None = None,
        search_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        if subject not in SUBJECT_LABELS:
            raise ValueError(
                f"알 수 없는 CS 과목 키: {subject!r}. 허용 목록: {sorted(SUBJECT_LABELS)}"
            )
        self.subject = subject
        self.label = SUBJECT_LABELS[subject]
        self._db_factory = db_factory or session_scope
        self._search_fn = search_fn or hybrid.search_with_meta

    def retrieve(self, query: str, k: int | None = None) -> RetrievalResult:
        """독립 DB 세션으로 해당 과목의 하이브리드 검색을 실행한다."""
        top_k = k or settings.top_k
        with self._db_factory() as db:
            meta = self._search_fn(db, query, self.subject, k=top_k)

        # search_fn 이 구형 list[dict] 를 돌려줘도 방어적으로 수용한다.
        if isinstance(meta, list):
            hits = meta
            max_sim = max((float(h.get("sim") or 0.0) for h in hits), default=0.0)
            return RetrievalResult(
                subject=self.subject,
                query=query,
                hits=hits,
                max_sim=max_sim,
                sources=hits_to_sources(hits, subject=self.subject),
                glossary_route="unknown",
                below_threshold=max_sim < settings.min_similarity,
            )

        hits = list(meta.get("hits") or [])
        max_sim = float(meta.get("max_sim") or 0.0)
        return RetrievalResult(
            subject=self.subject,
            query=query,
            hits=hits,
            max_sim=max_sim,
            sources=hits_to_sources(hits, subject=self.subject),
            glossary_route=str(meta.get("glossary_route", "disabled")),
            glossary_terms=list(meta.get("glossary_terms") or []),
            glossary_reason=str(meta.get("glossary_reason", "")),
            expanded_query=meta.get("expanded_query"),
            below_threshold=bool(
                meta.get("below_threshold", max_sim < settings.min_similarity)
            ),
        )


def get_subject_retriever(
    subject: str,
    db_factory: Callable[[], ContextManager[Any]] | None = None,
    search_fn: Callable[..., dict[str, Any]] | None = None,
) -> SubjectRetriever:
    """특정 과목의 `SubjectRetriever` 인스턴스를 생성한다."""
    return SubjectRetriever(subject=subject, db_factory=db_factory, search_fn=search_fn)


def all_subject_retrievers(
    db_factory: Callable[[], ContextManager[Any]] | None = None,
    search_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, SubjectRetriever]:
    """6개 CS 과목 전체에 대한 `SubjectRetriever` 딕셔너리를 반환한다."""
    return {
        subj: SubjectRetriever(subject=subj, db_factory=db_factory, search_fn=search_fn)
        for subj in SUBJECT_LABELS
    }
