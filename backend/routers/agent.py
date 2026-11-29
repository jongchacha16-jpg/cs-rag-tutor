"""LangGraph 멀티에이전트 전용 FastAPI 라우터 (`/agent/*`).

기존 `/rag/*` (Classic 파이프라인)와 완전히 분리되어 운영되며,
7단계 진단 HITL(지점 1), 다중 과목 CRAG + 평가 + HITL(지점 2),
그리고 X-Ray Mermaid 그래프 시각화 엔드포인트를 제공한다.
"""
from __future__ import annotations

import asyncio
import json
import threading
import uuid
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from core.config import settings
from db.postgres import session_scope
from services.agent.graph import build_tutor_master_graph, run_tutor_agent
from services.agent.hitl import get_checkpointer
from services.agent.profile_graph import build_diagnosis_graph
from services.agent.state import Command

router = APIRouter(prefix="/agent", tags=["agent"])

_graph_lock = threading.Lock()
_checkpointer_singleton: Any | None = None
_diagnosis_graph_cache: dict[bool, Any] = {}
_master_graph_cache: dict[tuple[bool, bool], Any] = {}


def _get_shared_checkpointer() -> Any:
    global _checkpointer_singleton
    if _checkpointer_singleton is None:
        with _graph_lock:
            if _checkpointer_singleton is None:
                _checkpointer_singleton = get_checkpointer()
    return _checkpointer_singleton


def _get_diagnosis_graph(enable_hitl: bool = True) -> Any:
    with _graph_lock:
        if enable_hitl not in _diagnosis_graph_cache:
            _diagnosis_graph_cache[enable_hitl] = build_diagnosis_graph(
                enable_hitl=enable_hitl,
                db_factory=session_scope,
                checkpointer=_get_shared_checkpointer(),
            )
        return _diagnosis_graph_cache[enable_hitl]


def _get_master_graph(enable_hitl: bool, enable_web_search: bool) -> Any:
    key = (enable_hitl, enable_web_search)
    with _graph_lock:
        if key not in _master_graph_cache:
            _master_graph_cache[key] = build_tutor_master_graph(
                db_factory=session_scope,
                use_llm=True,
                enable_crag=settings.langgraph_enable_crag,
                enable_evaluator=None,  # 비-HITL 은 설정(기본 False), HITL 시 자동 강제 ON
                enable_hitl=enable_hitl,
                enable_web_search=enable_web_search,
                checkpointer=_get_shared_checkpointer(),
                persist_history=True,
            )
        return _master_graph_cache[key]


def _extract_interrupt(result: dict[str, Any]) -> Any | None:
    items = result.get("__interrupt__")
    if not items:
        return None
    first = items[0]
    return getattr(first, "value", first)


# =============================================================================
# 요청/응답 스키마
# =============================================================================

class DiagnoseStartReq(BaseModel):
    user_id: str
    subject: str = "algorithms"
    intent_choice: int = Field(1, ge=1, le=5)
    experience_choice: int = Field(1, ge=1, le=4)
    tech_domain_choice: int = Field(6, ge=1, le=6)
    self_level_choice: int = Field(1, ge=1, le=4)
    goal_choice: int = Field(4, ge=1, le=5)
    target_role_choice: int = Field(6, ge=1, le=6)
    major_choice: int = Field(4, ge=1, le=4)
    remember_profile: bool = True
    enable_hitl: bool = True
    thread_id: str | None = None


class DiagnoseConfirmReq(BaseModel):
    thread_id: str
    user_id: str | None = None
    confirmed: bool = True
    remember_profile: bool = True
    # 다시 진단하기(confirmed=False) 시 수정된 선택 번호 전달 가능
    intent_choice: int | None = Field(None, ge=1, le=5)
    experience_choice: int | None = Field(None, ge=1, le=4)
    tech_domain_choice: int | None = Field(None, ge=1, le=6)
    self_level_choice: int | None = Field(None, ge=1, le=4)
    goal_choice: int | None = Field(None, ge=1, le=5)
    target_role_choice: int | None = Field(None, ge=1, le=6)
    major_choice: int | None = Field(None, ge=1, le=4)


class AgentChatReq(BaseModel):
    user_id: str
    subject: str = "algorithms"
    question: str
    thread_id: str | None = None
    enable_hitl: bool | None = None
    enable_web_search: bool | None = None


class AgentResumeReq(BaseModel):
    thread_id: str
    user_id: str | None = None
    decision: Literal["approved", "rejected"] = "approved"
    feedback: str = ""
    enable_web_search: bool | None = None


# =============================================================================
# 엔드포인트
# =============================================================================

def _format_profile_view(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "background": result.get("background"),
        "difficulty": result.get("difficulty"),
        "level_tier": result.get("level_tier"),
        "purpose": result.get("purpose"),
        "weak_areas": result.get("weak_areas") or [],
        "profile_summary": result.get("profile_summary"),
        "retrieval_top_k": result.get("retrieval_top_k"),
        "retrieval_strategy": result.get("retrieval_strategy"),
        "remember_profile": result.get("remember_profile", False),
    }


@router.post("/diagnose")
async def diagnose_profile(req: DiagnoseStartReq):
    """7단계 진단 실행 — `enable_hitl=True` 시 진단 확인 카드와 함께 `interrupt` 반환."""
    thread_id = req.thread_id or f"diag-{req.user_id}-{uuid.uuid4().hex[:8]}"
    graph = _get_diagnosis_graph(enable_hitl=req.enable_hitl)
    payload = req.model_dump(exclude={"thread_id", "enable_hitl"})
    payload["hitl_enabled"] = req.enable_hitl

    result = await asyncio.to_thread(
        run_tutor_agent,
        graph,
        payload,
        thread_id=thread_id,
        user_id=req.user_id,
        subject=req.subject,
    )
    intr = _extract_interrupt(result)
    if intr is not None:
        return {
            "thread_id": thread_id,
            "status": "interrupted",
            "interrupt": intr,
            "profile": _format_profile_view(result),
        }
    return {
        "thread_id": thread_id,
        "status": "completed",
        "interrupt": None,
        "profile": _format_profile_view(result),
    }


@router.post("/diagnose/confirm")
async def confirm_diagnosis(req: DiagnoseConfirmReq):
    """HITL 지점 1 재개 — `Command(resume=...)` 로 승인(저장) 또는 재진단 루프 수행."""
    graph = _get_diagnosis_graph(enable_hitl=True)
    resume_payload: dict[str, Any] = {
        "confirmed": req.confirmed,
        "remember_profile": req.remember_profile,
    }
    for key in (
        "intent_choice",
        "experience_choice",
        "tech_domain_choice",
        "self_level_choice",
        "goal_choice",
        "target_role_choice",
        "major_choice",
    ):
        val = getattr(req, key)
        if val is not None:
            resume_payload[key] = val

    result = await asyncio.to_thread(
        run_tutor_agent,
        graph,
        Command(resume=resume_payload),
        thread_id=req.thread_id,
        user_id=req.user_id,
    )
    intr = _extract_interrupt(result)
    return {
        "thread_id": req.thread_id,
        "status": "interrupted" if intr is not None else "completed",
        "interrupt": intr,
        "profile": _format_profile_view(result),
    }


@router.post("/chat")
async def agent_chat(req: AgentChatReq):
    """Master LangGraph 실행 (SSE: status → sources → notice → evaluation → interrupt|answer → done)."""
    use_hitl = settings.langgraph_enable_hitl if req.enable_hitl is None else req.enable_hitl
    # 비-HITL 일반 채팅은 사용자·과목 단위 고정 thread_id 를 쓰고, HITL 검토는 충돌 방지를 위해 턴별 ID 를 쓴다.
    # 멀티턴 대화 맥락(chat_history)은 양쪽 모두 PostgreSQL chat_turns 에서 최근 history_turns 건을 자동 로드한다.
    thread_id = req.thread_id or (
        f"chat-{req.user_id}-{req.subject}-{uuid.uuid4().hex[:8]}"
        if use_hitl
        else f"chat-{req.user_id}-{req.subject}"
    )
    use_web = (
        settings.langgraph_enable_web_search
        if req.enable_web_search is None
        else req.enable_web_search
    )
    graph = _get_master_graph(enable_hitl=use_hitl, enable_web_search=use_web)

    async def gen():
        yield {
            "event": "status",
            "data": json.dumps(
                {"thread_id": thread_id, "step": "running_master_graph"},
                ensure_ascii=False,
            ),
        }
        try:
            result = await asyncio.to_thread(
                run_tutor_agent,
                graph,
                {
                    "user_id": req.user_id,
                    "session_id": thread_id,
                    "subject": req.subject,
                    "question": req.question,
                    "hitl_enabled": use_hitl,
                },
                thread_id=thread_id,
                user_id=req.user_id,
                subject=req.subject,
            )
        except Exception as exc:
            yield {
                "event": "error",
                "data": json.dumps({"message": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False),
            }
            return

        if result.get("sources") is not None:
            yield {
                "event": "sources",
                "data": json.dumps(result.get("sources") or [], ensure_ascii=False),
            }
        if result.get("low_similarity_notice"):
            yield {
                "event": "notice",
                "data": json.dumps(result["low_similarity_notice"], ensure_ascii=False),
            }
        if result.get("evaluation_report"):
            yield {
                "event": "evaluation",
                "data": json.dumps(result["evaluation_report"], ensure_ascii=False),
            }

        intr = _extract_interrupt(result)
        if intr is not None:
            yield {
                "event": "interrupt",
                "data": json.dumps(
                    {"thread_id": thread_id, "payload": intr},
                    ensure_ascii=False,
                ),
            }
        else:
            yield {
                "event": "answer",
                "data": json.dumps(
                    {
                        "thread_id": thread_id,
                        "answer": result.get("final_answer", ""),
                        "datasources": result.get("datasources") or [],
                        "web_search_used": bool(result.get("web_search_used", False)),
                    },
                    ensure_ascii=False,
                ),
            }
        yield {
            "event": "done",
            "data": json.dumps(
                {
                    "thread_id": thread_id,
                    "status": "interrupted" if intr is not None else "completed",
                    "datasources": result.get("datasources") or [],
                },
                ensure_ascii=False,
            ),
        }

    return EventSourceResponse(gen())


@router.post("/chat/resume")
async def agent_chat_resume(req: AgentResumeReq):
    """HITL 지점 2 재개 — `Command(resume={'decision', 'feedback'})` 로 승인/피드백 재생성."""
    use_web = (
        settings.langgraph_enable_web_search
        if req.enable_web_search is None
        else req.enable_web_search
    )
    graph = _get_master_graph(enable_hitl=True, enable_web_search=use_web)
    try:
        result = await asyncio.to_thread(
            run_tutor_agent,
            graph,
            Command(resume={"decision": req.decision, "feedback": req.feedback}),
            thread_id=req.thread_id,
            user_id=req.user_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"HITL 재개 실패: {exc}") from exc

    intr = _extract_interrupt(result)
    return {
        "thread_id": req.thread_id,
        "status": "interrupted" if intr is not None else "completed",
        "answer": result.get("final_answer", ""),
        "sources": result.get("sources") or [],
        "datasources": result.get("datasources") or [],
        "evaluation_report": result.get("evaluation_report"),
        "iteration_count": result.get("iteration_count", 0),
        "saved_to_history": bool(result.get("saved_to_history", False)),
        "interrupt": intr,
    }


@router.get("/graph")
def inspect_graph(xray: bool = True, full: bool = True):
    """Master LangGraph 구조의 Mermaid 다이어그램 텍스트를 반환한다."""
    graph = build_tutor_master_graph(
        use_llm=False,
        enable_evaluator=full,
        enable_hitl=full,
    )
    mermaid = graph.get_graph(xray=xray).draw_mermaid()
    return {"mermaid": mermaid}
