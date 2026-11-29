"""7단계 학습자 진단 + HITL 지점 1(진단 확인) + 수준별 조건부 분기 모듈.

보내주신 '혼터디 AI' 진단 확인 화면과 `docs/langgraph/RAG_검색분석_및_LangGraph_설계.md` 를
구현하며, Q3 확정 사항(지점 1 HITL `interrupt` / `Command(resume=...)` + `enable_hitl` 스위치)
을 지원한다.
"""
from __future__ import annotations

from typing import Any, Callable, ContextManager, Literal

from core.config import settings
from db.repositories import ProfileRepository
from services.agent.prompts import (
    DOMAIN_FAMILIAR_SUBJECTS,
    EXPERIENCE_OPTIONS,
    GOAL_OPTIONS,
    INTENT_OPTIONS,
    MAJOR_OPTIONS,
    ROLE_CORE_SUBJECTS,
    SELF_LEVEL_OPTIONS,
    TARGET_ROLE_OPTIONS,
    TECH_DOMAIN_OPTIONS,
    build_personalized_system_message,
)
from services.agent.state import (
    END,
    HAS_LANGGRAPH,
    START,
    StateGraph,
    TutorAgentState,
    interrupt,
)
from services.indexing.subjects import SUBJECT_LABELS


# =============================================================================
# 1. 7단계 진단 파싱 노드 (Node 1 ~ Node 7)
# =============================================================================

def node_parse_intent(state: TutorAgentState) -> dict[str, Any]:
    """Node 1: 질문자 챗봇 의도 파악 (5개 선택지)."""
    choice = state.get("intent_choice", 1)
    return {
        "intent_choice": choice,
        "intent_label": INTENT_OPTIONS.get(choice, INTENT_OPTIONS[1]),
    }


def node_parse_experience(state: TutorAgentState) -> dict[str, Any]:
    """Node 2: CS/개발 경험 파악 (4개 선택지)."""
    choice = state.get("experience_choice", 1)
    return {
        "experience_choice": choice,
        "experience_label": EXPERIENCE_OPTIONS.get(choice, EXPERIENCE_OPTIONS[1]),
    }


def node_parse_tech_domain(state: TutorAgentState) -> dict[str, Any]:
    """Node 3: 경험한 기술 영역 파악 (6개 선택지)."""
    choice = state.get("tech_domain_choice", 6)
    return {
        "tech_domain_choice": choice,
        "tech_domain_label": TECH_DOMAIN_OPTIONS.get(choice, TECH_DOMAIN_OPTIONS[6]),
    }


def node_parse_self_level(state: TutorAgentState) -> dict[str, Any]:
    """Node 4: 현재 CS 이해·적용 수준 파악 (4개 선택지)."""
    choice = state.get("self_level_choice", 1)
    return {
        "self_level_choice": choice,
        "self_level_label": SELF_LEVEL_OPTIONS.get(choice, SELF_LEVEL_OPTIONS[1]),
    }


def node_parse_goal(state: TutorAgentState) -> dict[str, Any]:
    """Node 5: 학습 목표 파악 (5개 선택지)."""
    choice = state.get("goal_choice", 4)
    return {
        "goal_choice": choice,
        "goal_label": GOAL_OPTIONS.get(choice, GOAL_OPTIONS[4]),
    }


def node_parse_target_role(state: TutorAgentState) -> dict[str, Any]:
    """Node 6: 체계적 목표 직무 파악 (6개 선택지)."""
    choice = state.get("target_role_choice", 6)
    return {
        "target_role_choice": choice,
        "target_role_label": TARGET_ROLE_OPTIONS.get(choice, TARGET_ROLE_OPTIONS[6]),
    }


def node_parse_major(state: TutorAgentState) -> dict[str, Any]:
    """Node 7: 전공 배경 파악 (4개 선택지)."""
    choice = state.get("major_choice", 4)
    return {
        "major_choice": choice,
        "major_label": MAJOR_OPTIONS.get(choice, MAJOR_OPTIONS[4]),
    }


# =============================================================================
# 2. 종합 진단 프로파일 산출 로직 (배경 · 난이도 1~5 · 목적 · 약한 영역)
# =============================================================================

def _compute_background(major_choice: int) -> str:
    if major_choice in (1, 2):
        return "전공자"
    if major_choice == 3:
        return "비전공자"
    return "독학"


def _compute_difficulty(
    experience_choice: int,
    tech_domain_choice: int,
    self_level_choice: int,
    major_choice: int,
) -> int:
    """7단계 응답을 종합해 1~5 난이도를 산출한다."""
    self_base = {1: 1.0, 2: 2.0, 3: 3.0, 4: 3.5}.get(self_level_choice, 1.5)
    exp_adj = {1: -0.5, 2: 0.0, 3: 0.3, 4: 0.5}.get(experience_choice, 0.0)
    major_adj = {1: 0.5, 2: -0.5, 3: -0.5, 4: -0.3}.get(major_choice, 0.0)
    domain_adj = {1: 0.0, 2: 0.3, 3: 0.0, 4: 0.3, 5: -0.5, 6: -0.3}.get(tech_domain_choice, 0.0)

    raw = round(self_base + exp_adj + major_adj + domain_adj)
    return max(1, min(5, int(raw)))


def _compute_purpose(intent_choice: int, goal_choice: int) -> str:
    goal_to_purpose = {
        1: "실무 문제 해결",
        2: "취업·이직 준비",
        3: "기술 면접 집중 대비",
        4: "CS 기초 입문",
        5: "꾸준한 감 유지",
    }
    if intent_choice == 5 and goal_choice not in (1, 3):
        return "시험·자격증 이론 대비"
    return goal_to_purpose.get(goal_choice, "CS 기초 입문")


def _infer_weak_areas(
    tech_domain_choice: int,
    target_role_choice: int,
    self_level_choice: int,
    major_choice: int,
    explicit_weak: list[str] | None = None,
) -> list[str]:
    """목표 직무 필수 과목과 경험 영역의 차집합으로 약한 영역을 추론한다."""
    if explicit_weak:
        return list(dict.fromkeys(explicit_weak))

    if tech_domain_choice == 6 and self_level_choice >= 4 and major_choice in (1, 2):
        return []

    required = ROLE_CORE_SUBJECTS.get(target_role_choice, ROLE_CORE_SUBJECTS[6])
    familiar = DOMAIN_FAMILIAR_SUBJECTS.get(tech_domain_choice, set())

    if self_level_choice <= 2 or tech_domain_choice == 5:
        return required[:3]

    return [s for s in required if s not in familiar]


def node_synthesize_profile(state: TutorAgentState) -> dict[str, Any]:
    """Node 8: 배경·난이도(1~5)·목적·약한 영역 산출 및 진단 요약 카드 생성."""
    exp_c = state.get("experience_choice", 1)
    dom_c = state.get("tech_domain_choice", 6)
    lvl_c = state.get("self_level_choice", 1)
    goal_c = state.get("goal_choice", 4)
    role_c = state.get("target_role_choice", 6)
    maj_c = state.get("major_choice", 4)
    int_c = state.get("intent_choice", 1)

    background = _compute_background(maj_c)
    difficulty = _compute_difficulty(exp_c, dom_c, lvl_c, maj_c)
    level_tier: Literal["beginner", "intermediate", "advanced"] = (
        "beginner" if difficulty <= 2 else "intermediate" if difficulty == 3 else "advanced"
    )
    purpose = _compute_purpose(int_c, goal_c)
    weak_areas = _infer_weak_areas(dom_c, role_c, lvl_c, maj_c, state.get("weak_areas"))

    weak_display = ", ".join(SUBJECT_LABELS.get(w, w) for w in weak_areas) if weak_areas else "-"
    summary = (
        f"[{state.get('experience_label', '')}] 단계에서 [{state.get('tech_domain_label', '')}] "
        f"경험이 있으며, 현재 [{state.get('self_level_label', '')}] 수준입니다. "
        f"[{state.get('major_label', '')}] 배경을 바탕으로 [{state.get('target_role_label', '')}] "
        f"목표 아래 '{purpose}' 목적으로 학습을 진행합니다. "
        f"(산출 난이도: {difficulty}/5 · 우선 보강 영역: {weak_display})"
    )

    return {
        "background": background,
        "difficulty": difficulty,
        "level_tier": level_tier,
        "purpose": purpose,
        "weak_areas": weak_areas,
        "profile_summary": summary,
    }


# =============================================================================
# 3. 진단 결과 확인 노드 (HITL 지점 1: interrupt + Command(resume=...) 지원)
# =============================================================================

_DIAGNOSIS_CHOICE_KEYS = (
    "intent_choice",
    "experience_choice",
    "tech_domain_choice",
    "self_level_choice",
    "goal_choice",
    "target_role_choice",
    "major_choice",
)


def _persist_diagnosis_if_requested(
    state: TutorAgentState,
    updates: dict[str, Any],
    db_factory: Callable[[], ContextManager[Any]] | None,
) -> None:
    if db_factory is None:
        return
    user_id = state.get("user_id")
    remember = updates.get("remember_profile", state.get("remember_profile", False))
    if not user_id or not remember:
        return

    merged = {**state, **updates}
    payload = {
        "remember_profile": True,
        "background": merged.get("background", "독학"),
        "difficulty": merged.get("difficulty", 1),
        "level_tier": merged.get("level_tier", "beginner"),
        "purpose": merged.get("purpose", "CS 기초 입문"),
        "weak_areas": merged.get("weak_areas") or [],
        "profile_summary": merged.get("profile_summary", ""),
        "intent_label": merged.get("intent_label", ""),
        "experience_label": merged.get("experience_label", ""),
        "tech_domain_label": merged.get("tech_domain_label", ""),
        "self_level_label": merged.get("self_level_label", ""),
        "goal_label": merged.get("goal_label", ""),
        "target_role_label": merged.get("target_role_label", ""),
        "major_label": merged.get("major_label", ""),
    }
    try:
        with db_factory() as db:
            ProfileRepository.save_diagnosis(
                db, user_id, payload, subject=merged.get("subject")
            )
    except Exception:
        # DB 저장 실패가 진단 응답 자체를 깨뜨리지 않도록 격리
        pass


def make_confirm_profile_node(
    *,
    enable_hitl: bool | None = None,
    db_factory: Callable[[], ContextManager[Any]] | None = None,
):
    """HITL 지점 1(진단 요약 카드 확인)을 지원하는 확인 노드를 생성한다."""

    def node_confirm_profile(state: TutorAgentState) -> dict[str, Any]:
        use_hitl = (
            state.get("hitl_enabled", settings.langgraph_enable_hitl)
            if enable_hitl is None
            else enable_hitl
        )
        retries = state.get("re_diagnosis_count", 0)
        updates: dict[str, Any] = {}

        if use_hitl:
            weak_areas = state.get("weak_areas") or []
            weak_display = (
                ", ".join(SUBJECT_LABELS.get(w, w) for w in weak_areas) if weak_areas else "-"
            )
            review_card = {
                "type": "diagnosis_confirm",
                "background": state.get("background", "독학"),
                "difficulty": state.get("difficulty", 1),
                "difficulty_display": f"{state.get('difficulty', 1)}/5",
                "level_tier": state.get("level_tier", "beginner"),
                "purpose": state.get("purpose", "CS 기초 입문"),
                "weak_areas": weak_areas,
                "weak_areas_display": weak_display,
                "profile_summary": state.get("profile_summary", ""),
                "instruction": (
                    "진단 결과를 확인해 주세요. "
                    "'confirmed': true (네, 맞아요) / false (다시 진단하기), "
                    "'remember_profile': true/false (이 정보 기억하기)"
                ),
            }
            resume_val = interrupt(review_card)
            if isinstance(resume_val, dict):
                confirmed = bool(resume_val.get("confirmed", True))
                if "remember_profile" in resume_val:
                    updates["remember_profile"] = bool(resume_val["remember_profile"])
                # 재진단 시 새 선택 번호가 같이 넘어오면 즉시 상태에 반영
                for key in _DIAGNOSIS_CHOICE_KEYS:
                    if key in resume_val and resume_val[key] is not None:
                        updates[key] = int(resume_val[key])
                if "weak_areas" in resume_val:
                    updates["weak_areas"] = list(resume_val["weak_areas"] or [])
            elif isinstance(resume_val, str):
                low = resume_val.strip().lower()
                confirmed = low not in ("false", "retry", "no", "다시", "다시 진단하기", "rejected")
            else:
                confirmed = bool(resume_val)
        else:
            confirmed = state.get("profile_confirmed", True)

        if not confirmed:
            updates["profile_confirmed"] = False
            updates["re_diagnosis_count"] = retries + 1
            return updates

        updates["profile_confirmed"] = True
        updates["has_saved_profile"] = True
        _persist_diagnosis_if_requested(state, updates, db_factory)
        return updates

    return node_confirm_profile


# 기본 non-HITL 확인 노드 (단위 테스트 및 하위 호환용)
node_confirm_profile = make_confirm_profile_node(enable_hitl=False)


# =============================================================================
# 4. 조건부 엣지 & 수준별 설정 노드 (beginner / intermediate / advanced)
# =============================================================================

def route_after_confirm(
    state: TutorAgentState,
) -> Literal["retry_diagnosis", "beginner", "intermediate", "advanced"]:
    """진단 결과 확인 후 재진단 루프 또는 사용자 수준(난이도 1~5)별 노드로 분기."""
    if not state.get("profile_confirmed", True) and state.get("re_diagnosis_count", 0) <= 2:
        return "retry_diagnosis"
    tier = state.get("level_tier", "beginner")
    if tier in ("beginner", "intermediate", "advanced"):
        return tier
    return "beginner"


def node_setup_beginner(state: TutorAgentState) -> dict[str, Any]:
    """난이도 1~2/5 전용 노드: 기초 정의 중심 검색(top_k=4) + 입문용 System Message."""
    normalized = {**state, "level_tier": "beginner"}
    return {
        "level_tier": "beginner",
        "retrieval_top_k": 4,
        "retrieval_strategy": "basic_definition",
        "system_message": build_personalized_system_message(normalized),
    }


def node_setup_intermediate(state: TutorAgentState) -> dict[str, Any]:
    """난이도 3/5 전용 노드: 원리·비교 균형 검색(top_k=6) + 중급용 System Message."""
    normalized = {**state, "level_tier": "intermediate"}
    return {
        "level_tier": "intermediate",
        "retrieval_top_k": settings.top_k,
        "retrieval_strategy": "balanced_application",
        "system_message": build_personalized_system_message(normalized),
    }


def node_setup_advanced(state: TutorAgentState) -> dict[str, Any]:
    """난이도 4~5/5 전용 노드: 심화·트레이드오프 확장 검색(top_k=8) + 고급용 System Message."""
    normalized = {**state, "level_tier": "advanced"}
    return {
        "level_tier": "advanced",
        "retrieval_top_k": 8,
        "retrieval_strategy": "deep_tradeoff",
        "system_message": build_personalized_system_message(normalized),
    }


# =============================================================================
# 5. 독립 실행 가능한 7단계 진단 + HITL 서브그래프 빌더 (/agent/diagnose 용)
# =============================================================================

def build_diagnosis_graph(
    *,
    enable_hitl: bool = True,
    db_factory: Callable[[], ContextManager[Any]] | None = None,
    checkpointer: Any | None = None,
):
    """7단계 진단 → 종합 카드 → HITL 확인(재진단 루프) → 수준별 설정 단독 그래프."""
    if not HAS_LANGGRAPH:
        raise ImportError("langgraph 패키지가 필요합니다 (`pip install langgraph`).")

    builder = StateGraph(TutorAgentState)
    builder.add_node("parse_intent", node_parse_intent)
    builder.add_node("parse_experience", node_parse_experience)
    builder.add_node("parse_tech_domain", node_parse_tech_domain)
    builder.add_node("parse_self_level", node_parse_self_level)
    builder.add_node("parse_goal", node_parse_goal)
    builder.add_node("parse_target_role", node_parse_target_role)
    builder.add_node("parse_major", node_parse_major)
    builder.add_node("synthesize_profile", node_synthesize_profile)
    builder.add_node(
        "confirm_profile",
        make_confirm_profile_node(enable_hitl=enable_hitl, db_factory=db_factory),
    )
    builder.add_node("setup_beginner", node_setup_beginner)
    builder.add_node("setup_intermediate", node_setup_intermediate)
    builder.add_node("setup_advanced", node_setup_advanced)

    builder.add_edge(START, "parse_intent")
    builder.add_edge("parse_intent", "parse_experience")
    builder.add_edge("parse_experience", "parse_tech_domain")
    builder.add_edge("parse_tech_domain", "parse_self_level")
    builder.add_edge("parse_self_level", "parse_goal")
    builder.add_edge("parse_goal", "parse_target_role")
    builder.add_edge("parse_target_role", "parse_major")
    builder.add_edge("parse_major", "synthesize_profile")
    builder.add_edge("synthesize_profile", "confirm_profile")

    builder.add_conditional_edges(
        "confirm_profile",
        route_after_confirm,
        {
            "retry_diagnosis": "parse_intent",
            "beginner": "setup_beginner",
            "intermediate": "setup_intermediate",
            "advanced": "setup_advanced",
        },
    )
    builder.add_edge("setup_beginner", END)
    builder.add_edge("setup_intermediate", END)
    builder.add_edge("setup_advanced", END)

    return builder.compile(checkpointer=checkpointer)
