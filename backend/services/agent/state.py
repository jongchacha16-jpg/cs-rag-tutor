"""LangGraph 멀티에이전트 상태(State), 리듀서(Reducer), LangGraph 호환 레이어.

`LAR_04_LangGraph_Legal_Agent.ipynb` 의 병렬 응답 병합(`merge_agent_responses`)·
`Send` Map-Reduce 패턴과 `docs/langgraph/` 의 `Overwrite([])` 라운드 초기화·
7단계 진단 프로파일 상태를 하나의 타입 안전한 모듈로 통합한다.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

try:
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, Overwrite, RetryPolicy, Send, interrupt
    HAS_LANGGRAPH = True
except ImportError:  # pragma: no cover — langgraph 미설치 CI 환경에서도 단위 테스트 허용
    HAS_LANGGRAPH = False
    START = "__start__"
    END = "__end__"
    StateGraph = None  # type: ignore[assignment]

    @dataclass
    class Send:  # type: ignore[no-redef]
        node: str
        arg: Any

    @dataclass
    class Overwrite:  # type: ignore[no-redef]
        value: Any

    @dataclass
    class Command:  # type: ignore[no-redef]
        resume: Any = None
        update: dict[str, Any] | None = None
        goto: Any = None

    @dataclass
    class RetryPolicy:  # type: ignore[no-redef]
        max_attempts: int = 3

    def interrupt(value: Any) -> Any:  # type: ignore[misc]
        return value


# =============================================================================
# 1. 커스텀 상태 리듀서 (병렬 실행 시 안전 병합)
# =============================================================================

def merge_agent_responses(
    left: dict[str, dict[str, Any]] | None,
    right: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """복수 과목 서브에이전트가 병렬 반환한 응답 딕셔너리를 병합한다 (`LAR_04` 패턴).

    `right` 가 `{"__reset__": True}` 마커를 포함하면(예: HITL 반려 후 재검색 라운드)
    이전 라운드 응답을 비우고 새 라운드를 시작한다.
    """
    if right and right.get("__reset__"):
        return {k: v for k, v in right.items() if k != "__reset__"}
    merged = dict(left or {})
    if right:
        merged.update(right)
    return merged


def reduce_unique_hits(
    left: list[dict[str, Any]] | None,
    right: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """`chunk.id`(없으면 `url + section_path`) 기준 중복 제거, 첫 등장 순서 유지."""
    merged: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for item in (*(left or ()), *(right or ())):
        key = item.get("id")
        if key is None:
            key = (item.get("url", ""), item.get("section_path", ""), item.get("content", "")[:80])
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


def unwrap_overwrite(value: Any) -> Any:
    """직접 노드 함수를 호출하는 단위 테스트에서도 `Overwrite(x)` 를 쉽게 풀 수 있게 돕는다."""
    if isinstance(value, Overwrite):
        return value.value
    return value


# =============================================================================
# 2. 공통 지식 조각(Knowledge Strip) 및 Send 워커 스키마
# =============================================================================

class InformationStrip(TypedDict, total=False):
    """CRAG 정제 파이프라인이 산출하는 검증된 단일 근거 조각."""

    chunk_id: int | None
    content: str
    source: str
    section_path: str
    url: str
    subject: str
    tag: Literal["correct", "ambiguous_refined", "web_supplement"]
    relevance_score: float
    faithfulness_score: float
    origin: Literal["corpus", "web"]


class GradeWorkerInput(TypedDict, total=False):
    """1차 `Send` 워커 입력: 단일 검색 청크의 3단계 등급 평가."""

    question: str
    subject: str
    level_tier: str
    hit: dict[str, Any]


class RefineWorkerInput(TypedDict, total=False):
    """2차 `Send` 워커 입력: `ambiguous` 판정 청크에서 핵심 1~2문장 추출."""

    question: str
    subject: str
    level_tier: str
    hit: dict[str, Any]


# =============================================================================
# 3. 과목별 Corrective RAG 서브그래프 상태 (6개 CS 과목 공통 스키마)
# =============================================================================

class SubjectCragState(TypedDict, total=False):
    """단일 CS 과목 CRAG 서브그래프 상태.

    이중 `Send` Map-Reduce 채널(`graded_hits`, `refined_hits`)은 `operator.add` 로
    수집한 뒤 집계 노드에서 `Overwrite([])` 로 초기화하여 재검색 2라운드 오염을 방지한다.
    """

    # --- 입력 ---
    question: str
    subject: str
    level_tier: Literal["beginner", "intermediate", "advanced"]
    retrieval_top_k: int
    retrieval_strategy: str
    user_feedback: str
    system_message: str
    single_subject_mode: bool
    response_max_tokens: int
    chat_history: list[dict[str, str]]

    # --- 검색 상태 ---
    active_query: str
    retrieved_hits: list[dict[str, Any]]
    max_sim: float
    glossary_route: str
    glossary_terms: list[str]
    glossary_reason: str
    expanded_query: str | None
    below_threshold: bool
    early_rejected: bool

    # --- 이중 Send Map-Reduce 채널 ---
    graded_hits: Annotated[list[dict[str, Any]], operator.add]
    ambiguous_hits: list[dict[str, Any]]
    refined_hits: Annotated[list[dict[str, Any]], operator.add]

    # --- 정제 집계 & 루프 제어 ---
    knowledge_strips: list[InformationStrip]
    grade_counts: dict[str, int]
    rewrite_attempts: int
    web_search_used: bool
    web_search_reasons: list[str]
    low_similarity_notice: str | None

    # --- 서브그래프 최종 산출 ---
    node_answer: str
    node_sources: list[dict[str, Any]]
    is_final_personalized: bool


# =============================================================================
# 4. Master LangGraph 에이전트 상태 (진단 + Adaptive + CRAG + 평가 + HITL)
# =============================================================================

class TutorAgentState(TypedDict, total=False):
    """`build_tutor_master_graph` 의 전체 상태."""

    # --- 요청 메타 ---
    user_id: str
    session_id: str
    subject: str                 # 사용자가 선택한 기본 과목 (Adaptive 라우터가 다중 확장 가능)
    question: str
    user_tier: Literal["free", "paid"]
    response_max_tokens: int
    chat_history: list[dict[str, str]]
    has_saved_profile: bool

    # --- 7단계 진단 선택 번호 (1~5 / 1~4 / 1~6 ...) ---
    intent_choice: int           # 1~5
    experience_choice: int       # 1~4
    tech_domain_choice: int      # 1~6
    self_level_choice: int       # 1~4
    goal_choice: int             # 1~5
    target_role_choice: int      # 1~6
    major_choice: int            # 1~4

    # --- 7단계 파싱 결과 (텍스트 레이블) ---
    intent_label: str
    experience_label: str
    tech_domain_label: str
    self_level_label: str
    goal_label: str
    target_role_label: str
    major_label: str

    # --- 종합 진단 프로파일 (배경 · 난이도 1~5 · 목적 · 약한 영역) ---
    background: str
    difficulty: int
    level_tier: Literal["beginner", "intermediate", "advanced"]
    purpose: str
    weak_areas: list[str]
    profile_summary: str
    profile_confirmed: bool
    remember_profile: bool
    re_diagnosis_count: int

    # --- 수준별 동적 RAG 설정 & 맞춤형 System Message ---
    retrieval_top_k: int
    retrieval_strategy: str      # basic_definition | balanced_application | deep_tradeoff
    system_message: str

    # --- Adaptive 다중 도메인 라우팅 ---
    datasources: list[str]       # 예: ["algorithms"] 또는 ["os", "algorithms"] 또는 ["llm_fallback"]
    adaptive_strategy: str       # single_subject | multi_subject_compare | llm_fallback
    route_reason: str
    is_out_of_scope: bool

    # --- 과목별 병렬 CRAG 서브에이전트 결과 ---
    agent_responses: Annotated[dict[str, dict[str, Any]], merge_agent_responses]

    # --- 최종 통합 답변 & 출처 ---
    final_answer: str
    answer: str                  # 하위 호환 별칭 (final_answer 와 동일)
    sources: list[dict[str, Any]]
    low_similarity_notice: str | None
    web_search_used: bool

    # --- Self-RAG + 6축 평가 리포트 ---
    evaluation_report: dict[str, Any]
    eval_passed: bool
    eval_retry_count: int
    judge_errors: list[str]

    # --- HITL (interrupt / Command(resume=...)) ---
    hitl_enabled: bool
    user_decision: Literal["pending", "approved", "rejected"]
    user_feedback: str
    iteration_count: int
    saved_to_history: bool
