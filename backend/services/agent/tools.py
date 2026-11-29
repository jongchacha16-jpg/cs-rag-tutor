"""PostgreSQL 과목 검색 도구 래퍼 & 조건부 외부 웹 검색(Tavily) 선택적 슬롯.

Q2 확정 설계:
- 외부 웹 검색은 기본 OFF(`settings.langgraph_enable_web_search = False`).
- 스위치가 ON이고 API 키(또는 테스트용 주입 함수)가 준비된 상태에서 아래 3가지
  조건 중 하나 이상에 해당할 때만 보조 검색 슬롯이 작동한다:
  1. 용어사전(어휘문서) 미매칭 (`glossary_route in {"abstain", "none", "miss"}`)
  2. PostgreSQL 하이브리드 검색 유사도 낮음 (`max_sim < min_similarity`)
  3. 질문이 모호하여 CRAG 유효 근거(`knowledge_strips`)가 부족함
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, ContextManager

import httpx

from core import observability as obs
from core.config import settings
from services.retrieval.retriever import (
    RetrievalResult,
    SubjectRetriever,
    all_subject_retrievers,
)

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

# 과목별 도구 메타데이터 (Adaptive 라우터 및 디버깅 UI 설명용)
SUBJECT_TOOL_DESCRIPTIONS: dict[str, str] = {
    "algorithms": "알고리즘·자료구조 PostgreSQL 하이브리드 검색 (정렬, 탐색, 트리, 그래프, DP, 해시, 복잡도)",
    "os": "운영체제 PostgreSQL 하이브리드 검색 (프로세스, 스레드, 스케줄링, 데드락, 가상메모리, 동기화)",
    "database": "데이터베이스 PostgreSQL 하이브리드 검색 (트랜잭션, ACID, 인덱스, B-트리, 정규화, 격리수준)",
    "network": "네트워크 PostgreSQL 하이브리드 검색 (TCP/UDP, HTTP, DNS, TLS, OSI 계층, 혼잡제어)",
    "architecture": "컴퓨터구조 PostgreSQL 하이브리드 검색 (CPU 파이프라이닝, 캐시, 메모리 계층, ISA, TLB)",
    "software": "소프트웨어공학 PostgreSQL 하이브리드 검색 (디자인 패턴, SOLID, 테스트, 애자일, OOP)",
}


@dataclass
class WebSearchTriggerDecision:
    """조건부 웹 검색 발동 판단 결과."""

    should_search: bool
    reasons: list[str] = field(default_factory=list)


def should_trigger_web_search(
    *,
    enabled: bool | None = None,
    api_key: str | None = None,
    has_custom_search_fn: bool = False,
    glossary_route: str = "disabled",
    max_sim: float = 0.0,
    knowledge_strips: list[dict[str, Any]] | None = None,
    ambiguous_count: int = 0,
    correct_count: int = 0,
    min_similarity: float | None = None,
) -> WebSearchTriggerDecision:
    """Q2 확정 조건에 따라 선택적 외부 웹 검색 슬롯을 열지 결정한다.

    Returns
    -------
    WebSearchTriggerDecision
        `should_search=True` 와 함께 발동 사유 목록(`reasons`)을 반환한다.
        스위치가 꺼져 있거나 자격증명(및 주입 함수)이 없으면 무조건 `False`.
    """
    is_enabled = settings.langgraph_enable_web_search if enabled is None else enabled
    if not is_enabled:
        return WebSearchTriggerDecision(should_search=False, reasons=[])

    key = settings.tavily_api_key if api_key is None else api_key
    if not key and not has_custom_search_fn:
        return WebSearchTriggerDecision(
            should_search=False,
            reasons=["web_search_enabled_but_missing_tavily_api_key"],
        )

    threshold = settings.min_similarity if min_similarity is None else min_similarity
    strips = knowledge_strips or []
    reasons: list[str] = []

    # 조건 1: 어휘문서(용어사전)에 해당 개념이 없음
    if glossary_route in ("abstain", "none", "miss"):
        reasons.append(f"glossary_miss(route={glossary_route})")

    # 조건 2: PostgreSQL 하이브리드 검색 유사도가 임계치 미만
    if max_sim < threshold:
        reasons.append(f"low_similarity(max_sim={max_sim:.3f}<{threshold})")

    # 조건 3: 질문이 모호하거나 정제 후 유효 근거(correct)가 부족함
    if len(strips) == 0:
        reasons.append("insufficient_knowledge_strips(0)")
    elif ambiguous_count > 0 and correct_count == 0:
        reasons.append(f"ambiguous_query(ambiguous={ambiguous_count},correct=0)")

    return WebSearchTriggerDecision(should_search=bool(reasons), reasons=reasons)


def tavily_web_search(
    query: str,
    *,
    max_results: int = 3,
    api_key: str | None = None,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Tavily REST API 를 `httpx` 로 직접 호출해 보조 웹 근거를 조회한다.

    별도 `langchain-tavily` 의존성을 추가하지 않고 기존 `httpx` 를 재사용하며,
    Langfuse `agent.web_search` 스팬으로 호출을 기록한다.
    """
    key = api_key if api_key is not None else settings.tavily_api_key
    if not key:
        return []

    with obs.observe(
        "agent.web_search",
        as_type="retriever",
        input={"query": query, "max_results": max_results},
    ) as span:
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(
                    TAVILY_SEARCH_URL,
                    json={
                        "api_key": key,
                        "query": f"computer science {query}",
                        "search_depth": "basic",
                        "max_results": max_results,
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # pragma: no cover — 외부 네트워크 장애 격리
            logger.warning("Tavily 웹 검색 호출 실패 — 코퍼스 폴백으로 계속합니다: %s", exc)
            obs.safe_update(span, level="WARNING", status_message=f"{type(exc).__name__}: {exc}")
            return []

        results: list[dict[str, Any]] = []
        for idx, item in enumerate(payload.get("results") or [], start=1):
            content = (item.get("content") or "").strip()
            if not content:
                continue
            results.append(
                {
                    "id": -(1000 + idx),
                    "title": item.get("title") or "Web Reference",
                    "url": item.get("url") or "",
                    "section_path": "Web Search",
                    "content": content,
                    "sim": float(item.get("score") or 0.5),
                    "origin": "web",
                }
            )
        obs.safe_update(span, output={"count": len(results), "urls": [r["url"] for r in results]})
        return results


def build_subject_tools(
    db_factory: Callable[[], ContextManager[Any]] | None = None,
    search_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, SubjectRetriever]:
    """6개 CS 과목의 Thread-Safe `SubjectRetriever` 딕셔너리를 생성한다."""
    return all_subject_retrievers(db_factory=db_factory, search_fn=search_fn)


def run_subject_retrieval(
    retriever: SubjectRetriever | None,
    query: str,
    subject: str,
    k: int | None = None,
) -> RetrievalResult:
    """Retriever 가 주입되지 않은 드라이런 환경에서도 안전하게 빈 결과를 돌려준다."""
    if retriever is None:
        return RetrievalResult(
            subject=subject,
            query=query,
            hits=[],
            max_sim=0.0,
            sources=[],
            glossary_route="disabled",
            below_threshold=True,
        )
    return retriever.retrieve(query, k=k)
