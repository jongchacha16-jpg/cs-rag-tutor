"""하위 호환 래퍼 — 기존 `services.tutor.langgraph_tutor` 심볼을 `services.agent` 에서 re-export.

새로운 LangGraph 멀티에이전트 아키텍처는 `services/agent/` 패키지로 모듈화되었습니다:
- `services.agent.state`         : 상태 스키마 & 병렬 리듀서
- `services.agent.prompts`       : 7단계 진단 선택지 & 수준별/맞춤형 System Message
- `services.agent.profile_graph` : 7단계 진단 + HITL 지점 1 + 수준별 조건부 분기
- `services.agent.subject_crag`  : 6개 CS 과목 Corrective RAG 서브그래프 팩토리
- `services.agent.evaluator`     : Self-RAG 결정론적 게이트 + 6축 60점 평가
- `services.agent.hitl`          : HITL 지점 2 (`interrupt`/`Command(resume=...)`) + Checkpointer
- `services.agent.graph`         : Master LangGraph (`build_tutor_master_graph`)

기존 `test_langgraph_tutor.py` 및 단일 그래프 호출자를 깨뜨리지 않기 위해 모든 기존
심볼과 `build_tutor_graph()` 를 그대로 유지한다.
"""
from __future__ import annotations

from typing import Any, Literal

from core.config import settings
from services.agent.graph import build_tutor_master_graph
from services.agent.profile_graph import (
    _compute_background,
    _compute_difficulty,
    _compute_purpose,
    _infer_weak_areas,
    node_confirm_profile,
    node_parse_experience,
    node_parse_goal,
    node_parse_intent,
    node_parse_major,
    node_parse_self_level,
    node_parse_target_role,
    node_parse_tech_domain,
    node_setup_advanced,
    node_setup_beginner,
    node_setup_intermediate,
    node_synthesize_profile,
    route_after_confirm,
)
from services.agent.prompts import (
    BASE_RAG_RULES,
    DOMAIN_FAMILIAR_SUBJECTS,
    EXPERIENCE_OPTIONS,
    GOAL_OPTIONS,
    INTENT_OPTIONS,
    LEVEL_SYSTEM_PROMPTS,
    MAJOR_OPTIONS,
    PURPOSE_DIRECTIVES,
    ROLE_CORE_SUBJECTS,
    SELF_LEVEL_OPTIONS,
    TARGET_ROLE_OPTIONS,
    TECH_DOMAIN_OPTIONS,
    build_personalized_system_message,
)
from services.agent.state import END, HAS_LANGGRAPH, START, StateGraph, TutorAgentState
from services.indexing.subjects import SUBJECT_LABELS

TutorGraphState = TutorAgentState


def make_retrieve_node(db: Any | None = None):
    """기존 단일 DB 세션 주입 방식 하위 호환 검색 노드."""
    def node_retrieve_docs(state: TutorGraphState) -> dict[str, Any]:
        query = state.get("active_query") or state.get("question", "")
        subject = state.get("subject", "algorithms")
        k = state.get("retrieval_top_k", settings.top_k)

        if db is None:
            return {"retrieved_hits": [], "max_sim": 0.0, "sources": []}

        from services.retrieval.hybrid import search as hybrid_search

        hits = hybrid_search(db, query, subject, k=k)
        max_sim = max((h.get("sim", 0.0) for h in hits), default=0.0)
        sources = [
            {"n": i + 1, "title": h["title"], "url": h["url"], "section": h["section_path"]}
            for i, h in enumerate(hits)
        ]
        return {"retrieved_hits": hits, "max_sim": max_sim, "sources": sources}

    return node_retrieve_docs


def route_retrieval_quality(
    state: TutorGraphState,
) -> Literal["generate", "rewrite_query", "fallback_notice"]:
    """하위 호환 조건부 엣지: 검색 유사도(min_similarity=0.25) 기반 분기."""
    hits = state.get("retrieved_hits") or []
    max_sim = state.get("max_sim", 0.0)
    attempts = state.get("rewrite_attempts", 0)

    if hits and max_sim >= settings.min_similarity:
        return "generate"
    if attempts < 1 and state.get("question"):
        return "rewrite_query"
    return "fallback_notice"


def node_rewrite_query(state: TutorGraphState) -> dict[str, Any]:
    """하위 호환 질의 재작성 노드."""
    q = state.get("question", "")
    subject = state.get("subject", "algorithms")
    subject_label = SUBJECT_LABELS.get(subject, subject)
    strategy_hint = {
        "basic_definition": "definition overview concept",
        "balanced_application": "mechanism algorithm comparison",
        "deep_tradeoff": "time complexity tradeoff architecture optimization",
    }.get(state.get("retrieval_strategy", "balanced_application"), "")
    return {
        "active_query": f"{q} ({subject_label} {strategy_hint})".strip(),
        "rewrite_attempts": state.get("rewrite_attempts", 0) + 1,
    }


def node_fallback_notice(state: TutorGraphState) -> dict[str, Any]:
    """하위 호환 저유사도 공지 노드."""
    return {"low_similarity_notice": "관련 자료의 유사도가 낮아 일반 지식 위주로 답합니다."}


def build_tutor_graph(db: Any | None = None, use_llm: bool = True):
    """하위 호환 진입점: 새 Master LangGraph 를 반환한다."""
    from contextlib import contextmanager

    db_factory = None
    if db is not None:
        @contextmanager
        def _single_session():
            yield db
        db_factory = _single_session

    return build_tutor_master_graph(
        db_factory=db_factory,
        use_llm=use_llm,
        enable_hitl=False,
    )


__all__ = [
    "BASE_RAG_RULES",
    "DOMAIN_FAMILIAR_SUBJECTS",
    "END",
    "EXPERIENCE_OPTIONS",
    "GOAL_OPTIONS",
    "HAS_LANGGRAPH",
    "INTENT_OPTIONS",
    "LEVEL_SYSTEM_PROMPTS",
    "MAJOR_OPTIONS",
    "PURPOSE_DIRECTIVES",
    "ROLE_CORE_SUBJECTS",
    "SELF_LEVEL_OPTIONS",
    "START",
    "StateGraph",
    "TARGET_ROLE_OPTIONS",
    "TECH_DOMAIN_OPTIONS",
    "TutorGraphState",
    "_compute_background",
    "_compute_difficulty",
    "_compute_purpose",
    "_infer_weak_areas",
    "build_personalized_system_message",
    "build_tutor_graph",
    "build_tutor_master_graph",
    "make_retrieve_node",
    "node_confirm_profile",
    "node_fallback_notice",
    "node_parse_experience",
    "node_parse_goal",
    "node_parse_intent",
    "node_parse_major",
    "node_parse_self_level",
    "node_parse_target_role",
    "node_parse_tech_domain",
    "node_rewrite_query",
    "node_setup_advanced",
    "node_setup_beginner",
    "node_setup_intermediate",
    "node_synthesize_profile",
    "route_after_confirm",
    "route_retrieval_quality",
]
