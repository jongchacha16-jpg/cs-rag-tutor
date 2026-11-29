"""HITL (Human-in-the-Loop) 검토 노드 및 Checkpointer 팩토리 (Q3 확정 구현).

Q3 확정 사항:
- Checkpointer 팩토리: 기본은 `InMemorySaver`, 운영 DB 영속화 시
  `settings.langgraph_checkpointer = "postgres"` 로 `PostgresSaver` 전환 가능.
- HITL 지점 2 (답변 검토): `LAR_04_LangGraph_Legal_Agent.ipynb` 의 `human_review_node`
  패턴과 동일하게 `interrupt(review_data)` 로 중단 → `Command(resume=...)` 로
  `approved` (대화 저장·종료) 또는 `rejected` + `user_feedback` (최대 3회 재생성 루프) 처리.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, ContextManager, Literal

from core.config import settings
from db.repositories import ChatHistoryRepository
from services.agent.state import HAS_LANGGRAPH, TutorAgentState, interrupt

logger = logging.getLogger(__name__)


# =============================================================================
# 1. Checkpointer 팩토리 (InMemorySaver 기본 + PostgresSaver 전환 슬롯)
# =============================================================================

def get_checkpointer(kind: Literal["memory", "postgres"] | None = None) -> Any:
    """설정에 따라 LangGraph Checkpointer 를 반환한다.

    - `"memory"` (기본): `langgraph.checkpoint.memory.InMemorySaver`
    - `"postgres"`: `langgraph.checkpoint.postgres.PostgresSaver` (선택 패키지 설치 필요)
    """
    if not HAS_LANGGRAPH:
        return None

    target = kind or settings.langgraph_checkpointer
    if target == "postgres":
        try:
            from langgraph.checkpoint.postgres import PostgresSaver  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "LANGGRAPH_CHECKPOINTER=postgres 를 사용하려면 선택 패키지가 필요합니다: "
                "`pip install langgraph-checkpoint-postgres`"
            ) from exc
        saver_cm = PostgresSaver.from_conn_string(settings.database_url)
        saver = saver_cm.__enter__()
        saver.setup()
        return saver

    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver()


# =============================================================================
# 2. HITL 지점 2: 최종 답변 + 평가 리포트 검토 (`interrupt` + `Command(resume=...)`)
# =============================================================================

def _parse_review_resume(human_response: Any) -> tuple[Literal["approved", "rejected"], str]:
    """`Command(resume=...)` 로 전달된 다양한 사용자 응답 형식을 정규화한다."""
    if isinstance(human_response, dict):
        raw_dec = str(human_response.get("decision", "approved")).strip().lower()
        feedback = str(human_response.get("feedback", "")).strip()
        if raw_dec in ("rejected", "reject", "no", "false", "반려", "수정"):
            return "rejected", feedback or "답변의 근거와 설명을 더 명확하게 보완해 주세요."
        return "approved", feedback

    if isinstance(human_response, str):
        text = human_response.strip()
        low = text.lower()
        if low in ("approved", "approve", "ok", "yes", "y", "승인", "네", "좋아요"):
            return "approved", ""
        if low in ("rejected", "reject", "no", "n", "반려"):
            return "rejected", "답변을 다시 검토하고 보완해 주세요."
        # 그 외 자유 텍스트는 수정 피드백을 담은 반려로 해석
        return "rejected", text

    return ("approved", "") if human_response else ("rejected", "답변을 다시 검토해 주세요.")


def make_human_review_node(*, max_iterations: int | None = None):
    """최종 답변과 평가 리포트를 제시하고 사용자 승인/피드백을 기다리는 HITL 노드."""
    max_iter = max_iterations or settings.langgraph_max_hitl_iterations

    def human_review_node(state: TutorAgentState) -> dict[str, Any]:
        report = state.get("evaluation_report") or {}
        review_data = {
            "type": "answer_review",
            "question": state.get("question", ""),
            "final_answer": state.get("final_answer", ""),
            "sources": state.get("sources") or [],
            "evaluation_report": report,
            "total_score": report.get("total_score"),
            "max_score": report.get("max_score", 60),
            "faithfulness": report.get("faithfulness"),
            "answer_relevance": report.get("answer_relevance"),
            "brief_evaluation": report.get("brief_evaluation", ""),
            "iteration_count": state.get("iteration_count", 0),
            "max_iterations": max_iter,
            "instruction": (
                "답변을 승인하려면 {'decision': 'approved'}, "
                "수정을 요청하려면 {'decision': 'rejected', 'feedback': '요청사항'} 으로 재개하세요."
            ),
        }
        human_response = interrupt(review_data)
        decision, feedback = _parse_review_resume(human_response)
        return {
            "user_decision": decision,
            "user_feedback": feedback,
        }

    return human_review_node


def route_after_human_review(
    state: TutorAgentState,
) -> Literal["approved", "rejected"]:
    """사용자 검토 결과에 따라 승인 또는 반려 노드로 분기한다."""
    return "rejected" if state.get("user_decision") == "rejected" else "approved"


def _save_chat_turn_safe(
    state: TutorAgentState,
    db_factory: Callable[[], ContextManager[Any]] | None,
) -> bool:
    if db_factory is None:
        return False
    user_id = state.get("user_id")
    question = state.get("question")
    answer = state.get("final_answer")
    if not (user_id and question and answer):
        return False
    subject = state.get("subject") or (state.get("datasources") or ["algorithms"])[0]
    try:
        with db_factory() as db:
            ChatHistoryRepository.save_turn(
                db,
                user_id=user_id,
                subject=subject,
                question=question,
                answer=answer,
                sources=state.get("sources") or [],
            )
        return True
    except Exception as exc:  # pragma: no cover — DB 저장 오류 격리
        logger.warning("HITL 승인 대화 저장 실패 — 응답은 유지합니다: %s", exc)
        return False


def make_approved_node(
    *,
    db_factory: Callable[[], ContextManager[Any]] | None = None,
    persist_history: bool = True,
):
    """승인된 최종 답변을 확정하고 선택적으로 PostgreSQL `chat_turns` 에 저장한다."""

    def approved_node(state: TutorAgentState) -> dict[str, Any]:
        saved = _save_chat_turn_safe(state, db_factory) if persist_history else False
        return {
            "user_decision": "approved",
            "answer": state.get("final_answer", ""),
            "saved_to_history": saved,
        }

    return approved_node


def make_rejected_node(*, max_iterations: int | None = None):
    """반려된 답변의 반복 횟수를 누적하고, 한도 내면 피드백과 함께 재검색 라운드를 준비한다."""
    max_iter = max_iterations or settings.langgraph_max_hitl_iterations

    def rejected_node(state: TutorAgentState) -> dict[str, Any]:
        next_iter = state.get("iteration_count", 0) + 1
        feedback = (state.get("user_feedback") or "").strip()
        updates: dict[str, Any] = {
            "iteration_count": next_iter,
            "user_feedback": feedback,
            "eval_retry_count": 0,
            # 다음 라운드에서 과목 서브에이전트 응답을 깨끗이 다시 모으도록 초기화 마커 전송
            "agent_responses": {"__reset__": True},
        }
        if next_iter >= max_iter:
            updates["user_decision"] = "approved"
        return updates

    return rejected_node


def make_route_after_rejected(*, max_iterations: int | None = None):
    """반려 횟수가 최대치(기본 3회) 미만이면 `analyze_question` 으로 루프, 도달 시 안전 종료."""
    max_iter = max_iterations or settings.langgraph_max_hitl_iterations

    def route_after_rejected(state: TutorAgentState) -> Literal["retry", "stop"]:
        if state.get("iteration_count", 0) < max_iter:
            return "retry"
        return "stop"

    return route_after_rejected
