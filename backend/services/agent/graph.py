"""Master LangGraph 멀티에이전트 CS RAG 튜터 그래프.

통합 아키텍처 (`LAR_04_LangGraph_Legal_Agent.ipynb` + `docs/langgraph/` 4대 설계):
1. **진단 및 수준별 조건부 분기 (`profile_graph`)**:
   - 저장된 프로파일(`ProfileRepository.get_diagnosis`) 복원 또는 7단계 진단 + HITL 지점 1
   - `beginner(k=4)` / `intermediate(k=6)` / `advanced(k=8)` + 4요소 맞춤형 System Message
2. **Adaptive 다중 도메인 라우팅 (`analyze_question`)**:
   - 규칙 우선(범위 밖 차단 + 6과목 키워드·비교 구문 탐지) + LLM 보조 라우터
   - 단일 과목 / 복수 과목 병렬 Fan-out(최대 3과목) / 범위 밖 `llm_fallback`
3. **6개 CS 과목 Corrective RAG 서브에이전트 (`subject_crag` 팩토리)**:
   - `search_algorithms` ~ `search_software` 를 `build_subject_crag_subgraph(subject)` 로 동적 생성
   - 병렬 실행 결과를 `merge_agent_responses` 리듀서로 안전 병합
   - Q2 선택적 웹검색 슬롯(스위치 ON + 어휘미매칭·저유사도·모호질문 시 보조)
4. **답변 통합 + Self-RAG/6축 평가 + HITL 지점 2**:
   - `synthesize_final_answer` → `evaluate_answer` (결정론적 `THRESHOLDS` + `judge_error` 격리)
   - `enable_hitl=True`: `human_review` (`interrupt`) → `approved` / `rejected → analyze_question` (최대 3회)
   - `enable_hitl=False`: 자동 품질 게이트(환각 FAIL 시 최대 2회 재생성) → `approved` → `END`
"""
from __future__ import annotations

import re
from typing import Any, Callable, ContextManager

from core import observability as obs
from core.config import settings
from db.repositories import ChatHistoryRepository, ProfileRepository
from services.agent import llm_adapter
from services.agent.evaluator import make_evaluate_node
from services.agent.hitl import (
    get_checkpointer,
    make_approved_node,
    make_human_review_node,
    make_rejected_node,
    make_route_after_rejected,
    route_after_human_review,
)
from services.agent.profile_graph import (
    make_confirm_profile_node,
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
    ADAPTIVE_ROUTER_SYSTEM,
    FALLBACK_OUT_OF_SCOPE_SYSTEM,
    SYNTHESIZE_FINAL_INSTRUCTION,
    build_personalized_system_message,
)
from services.agent.state import (
    END,
    HAS_LANGGRAPH,
    START,
    StateGraph,
    TutorAgentState,
)
from services.agent.subject_crag import build_subject_crag_subgraph
from services.agent.tools import build_subject_tools
from services.indexing.subjects import SUBJECT_LABELS
from services.retrieval.retriever import SubjectRetriever

ALL_SUBJECTS: tuple[str, ...] = tuple(SUBJECT_LABELS.keys())

# =============================================================================
# 1. 규칙 우선 Adaptive 라우터 키워드 테이블 (결정적·지연 0ms)
# =============================================================================

SUBJECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "algorithms": (
        "알고리즘", "자료구조", "정렬", "퀵정렬", "병합정렬", "합병정렬", "힙", "우선순위 큐",
        "스택", "큐", "해시", "트리", "이진 탐색", "그래프", "다익스트라", "dfs", "bfs",
        "동적 계획법", "dp", "그리디", "탐욕", "시간복잡도", "빅오", "quicksort", "mergesort",
        "heapsort", "b-tree", "b+tree", "priority queue", "hash table", "recursion", "재귀",
        "위상 정렬", "topological",
    ),
    "os": (
        "운영체제", "os", "프로세스", "스레드", "멀티스레드", "스케줄링", "컨텍스트 스위치",
        "문맥 교환", "데드락", "교착 상태", "deadlock", "가상 메모리", "페이징", "세그멘테이션",
        "페이지 폴트", "뮤텍스", "세마포어", "동기화", "임계 구역", "커널", "시스템 콜",
        "virtual memory", "paging", "mutex", "semaphore", "scheduling",
    ),
    "database": (
        "데이터베이스", "db", "dbms", "sql", "트랜잭션", "acid", "인덱스", "정규화", "조인",
        "mvcc", "격리 수준", "isolation", "락", "2pl", "낙관적 락", "비관적 락", "샤딩",
        "리플리케이션", "nosql", "b+트리", "뷰", "쿼리 최적화", "실행 계획", "transaction",
    ),
    "network": (
        "네트워크", "tcp", "udp", "http", "https", "dns", "tls", "ssl", "osi", "ip",
        "라우팅", "패킷", "소켓", "3-way handshake", "핸드셰이크", "혼잡 제어", "흐름 제어",
        "로드 밸런서", "프록시", "cdn", "arp", "nat", "rest", "websocket", "quic",
    ),
    "architecture": (
        "컴퓨터구조", "컴퓨터 구조", "cpu", "파이프라이닝", "파이프라인", "캐시", "l1", "l2",
        "캐시 일관성", "메모리 계층", "레지스터", "alu", "isa", "risc", "cisc", "분기 예측",
        "인터럽트", "dma", "tlb", "캐시 미스", "compulsory miss", "endian", "엔디안",
    ),
    "software": (
        "소프트웨어공학", "소프트웨어 공학", "디자인 패턴", "싱글톤", "팩토리", "옵저버",
        "solid", "객체지향", "oop", "다형성", "캡슐화", "의존성 주입", "di", "리팩토링",
        "테스트", "tdd", "ci/cd", "애자일", "스크럼", "클린 아키텍처", "msa", "결합도", "응집도",
    ),
}

_COMPARE_PATTERNS = re.compile(
    r"(비교|차이|관계|연결|연계|함께|vs\.?|versus|와\s+\S+|과\s+\S+)",
    re.IGNORECASE,
)
# LLM 라우터 보조 호출용 비교 패턴 — 단순 조사("~와 그 이유는?")에서 불필요한 1회 호출 방지
_LLM_ROUTER_COMPARE_RE = re.compile(
    r"(비교|차이|관계|연결|연계|vs\.?|versus)",
    re.IGNORECASE,
)

_OUT_OF_SCOPE_KEYWORDS = (
    "점심", "저녁", "아침 메뉴", "메뉴 추천", "맛집", "날씨", "여행지", "주식 추천",
    "로또", "연애", "다이어트", "레시피", "영화 추천", "운세", "축구 경기", "야구 경기",
)

_DIAGNOSIS_INPUT_KEYS = (
    "intent_choice",
    "experience_choice",
    "tech_domain_choice",
    "self_level_choice",
    "goal_choice",
    "target_role_choice",
    "major_choice",
)


def detect_subjects_by_rules(
    question: str,
    default_subject: str | None = None,
) -> tuple[list[str], str, str]:
    """규칙 우선으로 질문의 대상 CS 과목(단일/복수/범위 밖)을 판별한다.

    Returns
    -------
    (datasources, adaptive_strategy, reason)
    """
    q = (question or "").strip()
    low = q.lower()

    matched: list[tuple[str, int]] = []
    for subj, kws in SUBJECT_KEYWORDS.items():
        hits = 0
        for kw in kws:
            if kw.isascii():
                if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", low):
                    hits += 1
            else:
                if kw in low:
                    hits += 1
        if hits > 0:
            matched.append((subj, hits))

    matched.sort(key=lambda pair: -pair[1])
    matched_subjects = [s for s, _ in matched]

    # 1) CS 키워드가 전혀 없고 명백한 일상/잡담 키워드가 있으면 범위 밖 차단
    if not matched_subjects and any(oos in low for oos in _OUT_OF_SCOPE_KEYWORDS):
        return ["llm_fallback"], "llm_fallback", "규칙 탐지: CS 6과목 범위 밖 일상 질문"

    # 2) 복수 과목 키워드 + 비교/연계 표현이 함께 나오면 병렬 다중 과목 라우팅 (최대 3과목)
    if len(matched_subjects) >= 2 and _COMPARE_PATTERNS.search(q):
        top_multi = matched_subjects[:3]
        return (
            top_multi,
            "multi_subject_compare",
            f"규칙 탐지: 복수 과목 비교·연계 질문 ({', '.join(top_multi)})",
        )

    # 3) 복수 과목 키워드가 뚜렷이 2개 이상 매칭됐고 기본 과목 외 다른 과목이 강하면 최대 2과목 병렬
    if len(matched) >= 2 and matched[1][1] >= 2:
        top_multi = matched_subjects[:2]
        return (
            top_multi,
            "multi_subject_compare",
            f"규칙 탐지: 복수 과목 핵심 키워드 동시 등장 ({', '.join(top_multi)})",
        )

    # 4) 사용자가 명시한 기본 과목이 있고, 단일 과목 질문이면 기본 과목 우선(평가 일관성 보장)
    if default_subject in SUBJECT_LABELS:
        if matched_subjects and matched_subjects[0] != default_subject and len(matched) == 1 and matched[0][1] >= 2:
            # 예: algorithms 탭에서 "TCP와 UDP" 는 아니지만 명확히 다른 과목 핵심어가 2개 이상일 때
            return (
                [matched_subjects[0]],
                "single_subject",
                f"규칙 탐지: 질문 핵심어 기준 {matched_subjects[0]} 단일 과목 라우팅",
            )
        return (
            [default_subject],
            "single_subject",
            f"규칙 탐지: 선택 과목({default_subject}) 단일 라우팅",
        )

    if matched_subjects:
        return (
            [matched_subjects[0]],
            "single_subject",
            f"규칙 탐지: 키워드 매칭 단일 과목({matched_subjects[0]})",
        )

    return ["algorithms"], "single_subject", "기본 과목(algorithms) 폴백 라우팅"


# =============================================================================
# 2. Master Graph 진입·라우팅·통합·폴백 노드 팩토리
# =============================================================================

def _resolve_response_max_tokens(tier: str) -> int:
    return settings.paid_max_tokens if tier == "paid" else settings.free_max_tokens


def _make_entry_profile_node(
    db_factory: Callable[[], ContextManager[Any]] | None,
):
    def entry_profile_check(state: TutorAgentState) -> dict[str, Any]:
        # 1) 과금 티어 조회: 명시 지정 → DB(UserProfile.tier) 읽기 전용 조회 → 기본 free
        tier = state.get("user_tier")
        user_id = state.get("user_id")
        subject = state.get("subject", "algorithms")
        if tier not in ("free", "paid"):
            tier = "free"
            if db_factory is not None and user_id:
                try:
                    with db_factory() as db:
                        tier = ProfileRepository.get_tier(db, user_id)
                except Exception:
                    tier = "free"

        # 2) 사용자별 단기 대화 메모리 로드 (classic chain.py 와 동일하게 최근 history_turns 건)
        if state.get("chat_history") is not None:
            chat_history = list(state.get("chat_history") or [])
        else:
            chat_history = []
            if db_factory is not None and user_id:
                try:
                    with db_factory() as db:
                        turns = ChatHistoryRepository.recent_turns(
                            db, user_id, subject, limit=settings.history_turns
                        )
                    chat_history = [
                        {"role": t["role"], "content": t["content"]}
                        for t in turns
                        if t.get("role") in ("user", "assistant") and t.get("content")
                    ]
                except Exception:
                    chat_history = []

        common_updates: dict[str, Any] = {
            "user_tier": tier,
            "response_max_tokens": state.get("response_max_tokens")
            or _resolve_response_max_tokens(tier),
            "chat_history": chat_history,
        }

        # 이미 상태에 진단 선택 번호가 직접 들어온 경우 -> 7단계 진단 경로 실행
        if any(state.get(k) is not None for k in _DIAGNOSIS_INPUT_KEYS):
            return {**common_updates, "has_saved_profile": False}

        # 이미 호출자가 level_tier 를 채워 넘긴 경우 -> 진단 스킵
        if state.get("level_tier") in ("beginner", "intermediate", "advanced"):
            return {**common_updates, "has_saved_profile": True}

        # PostgreSQL `user_profiles.profile_meta` 에 기억된 진단이 있으면 복원
        if db_factory is not None and user_id:
            try:
                with db_factory() as db:
                    saved = ProfileRepository.get_diagnosis(db, user_id)
                if saved:
                    return {
                        **common_updates,
                        **saved,
                        "has_saved_profile": True,
                        "profile_confirmed": True,
                    }
            except Exception:
                pass

        # 진단 없이 바로 질문한 경우 기본 중급/입문 프로파일로 안전 진입
        return {
            **common_updates,
            "has_saved_profile": True,
            "background": state.get("background", "독학"),
            "difficulty": state.get("difficulty", 3),
            "level_tier": state.get("level_tier", "intermediate"),
            "purpose": state.get("purpose", "CS 기초 입문"),
            "weak_areas": state.get("weak_areas") or [],
        }

    return entry_profile_check


def route_entry_profile(state: TutorAgentState) -> str:
    if not state.get("has_saved_profile", False):
        return "run_diagnosis"
    tier = state.get("level_tier", "intermediate")
    return tier if tier in ("beginner", "intermediate", "advanced") else "intermediate"


def make_analyze_question_node(*, use_llm: bool = True):
    """Adaptive 다중 도메인 라우터 노드 (규칙 우선 + LLM 보조)."""

    def analyze_question(state: TutorAgentState) -> dict[str, Any]:
        question = state.get("question", "")
        default_subject = state.get("subject")
        feedback = (state.get("user_feedback") or "").strip()

        datasources, strategy, reason = detect_subjects_by_rules(
            question, default_subject=default_subject
        )

        # LLM 보조 판단:
        # 1) 범위 밖 확정이나 명확한 다중 과목 비교는 지연/비용 없이 규칙 그대로 사용
        # 2) 비교·복합 표현이 있거나 사용자 피드백이 들어왔거나 기본 과목이 미지정이면 LLM 확인
        need_llm = (
            use_llm
            and strategy != "llm_fallback"
            and (
                bool(feedback)
                or default_subject not in SUBJECT_LABELS
                or bool(_LLM_ROUTER_COMPARE_RE.search(question))
            )
        )
        if need_llm:
            user_prompt = (
                f"[현재 선택 과목] {default_subject or '미지정'}\n"
                f"[질문] {question}\n"
                f"[이전 사용자 피드백] {feedback or '없음'}\n"
                f"[규칙 1차 제안] datasources={datasources}, strategy={strategy}"
            )
            res = llm_adapter.invoke_json(
                system=ADAPTIVE_ROUTER_SYSTEM,
                user_content=user_prompt,
                max_tokens=180,
                default=None,
            )
            if res.ok and isinstance(res.data, dict):
                raw_ds = res.data.get("datasources")
                if isinstance(raw_ds, list) and raw_ds:
                    valid = [d for d in raw_ds if d in SUBJECT_LABELS or d == "llm_fallback"]
                    if "llm_fallback" in valid:
                        datasources = ["llm_fallback"]
                        strategy = "llm_fallback"
                        reason = str(res.data.get("reason", "LLM 라우터: 범위 밖 판정"))
                    elif valid:
                        datasources = list(dict.fromkeys(valid))[:3]
                        strategy = (
                            "multi_subject_compare"
                            if len(datasources) >= 2
                            else "single_subject"
                        )
                        reason = str(res.data.get("reason", reason))

        is_oos = datasources == ["llm_fallback"]
        return {
            "datasources": datasources,
            "adaptive_strategy": strategy,
            "route_reason": reason,
            "is_out_of_scope": is_oos,
        }

    return analyze_question


def route_datasources(state: TutorAgentState) -> str | list[str]:
    """Adaptive 라우터 결과에 따라 1~3개 과목 서브에이전트를 병렬 실행하거나 폴백한다."""
    ds = state.get("datasources") or []
    if not ds or "llm_fallback" in ds or state.get("is_out_of_scope"):
        return "llm_fallback"
    targets = [f"search_{s}" for s in ds if s in SUBJECT_LABELS]
    return targets or ["search_algorithms"]


def _make_subject_wrapper_node(subject: str, subgraph: Any):
    """과목별 CRAG 서브그래프를 호출해 `agent_responses[subject]` 에 병합하는 래퍼 노드."""

    def run_subject_agent(state: TutorAgentState) -> dict[str, Any]:
        datasources = state.get("datasources") or []
        single_mode = len(datasources) == 1
        sys_msg = state.get("system_message", "")
        if single_mode and (not sys_msg or subject != state.get("subject")):
            sys_msg = build_personalized_system_message({**state, "subject": subject})
        max_tokens = state.get("response_max_tokens") or _resolve_response_max_tokens(
            state.get("user_tier", "free")
        )

        sub_input = {
            "question": state.get("question", ""),
            "subject": subject,
            "level_tier": state.get("level_tier", "intermediate"),
            "retrieval_top_k": state.get("retrieval_top_k") or settings.top_k,
            "retrieval_strategy": state.get("retrieval_strategy", "balanced_application"),
            "user_feedback": state.get("user_feedback", ""),
            "system_message": sys_msg,
            "single_subject_mode": single_mode,
            "response_max_tokens": max_tokens,
            "chat_history": list(state.get("chat_history") or []),
            "active_query": state.get("question", ""),
            "rewrite_attempts": 0,
            "web_search_used": False,
        }
        out = subgraph.invoke(sub_input)
        payload = {
            "subject": subject,
            "subject_label": SUBJECT_LABELS[subject],
            "answer": out.get("node_answer", ""),
            "sources": out.get("node_sources") or [],
            "knowledge_strips": out.get("knowledge_strips") or [],
            "max_sim": float(out.get("max_sim") or 0.0),
            "glossary_route": out.get("glossary_route", "disabled"),
            "below_threshold": bool(out.get("below_threshold", False)),
            "early_rejected": bool(out.get("early_rejected", False)),
            "is_final_personalized": bool(out.get("is_final_personalized", False)),
            "web_search_used": bool(out.get("web_search_used", False)),
            "web_search_reasons": list(out.get("web_search_reasons") or []),
            "low_similarity_notice": out.get("low_similarity_notice"),
            "grade_counts": dict(out.get("grade_counts") or {}),
        }
        return {"agent_responses": {subject: payload}}

    run_subject_agent.__name__ = f"search_{subject}"
    return run_subject_agent


def make_llm_fallback_node(*, use_llm: bool = True):
    """CS 범위 밖 질문에 정중히 안내하고 학습 주제로 복귀시키는 폴백 노드."""

    def llm_fallback_node(state: TutorAgentState) -> dict[str, Any]:
        subject = state.get("subject", "algorithms")
        subject_label = SUBJECT_LABELS.get(subject, subject)
        question = state.get("question", "")

        if not use_llm:
            ans = (
                f"질문하신 내용은 현재 CS 6과목 학습 범위 밖입니다. "
                f"현재 과목({subject_label}) 관련 CS 개념을 질문해 주시면 근거 자료와 함께 자세히 설명해 드릴게요."
            )
        else:
            res = llm_adapter.invoke_text(
                system=FALLBACK_OUT_OF_SCOPE_SYSTEM.format(subject_label=subject_label),
                user_content=question,
                max_tokens=256,
                fallback=(
                    f"질문하신 내용은 CS 학습 범위 밖입니다. "
                    f"{subject_label} 관련 개념에 대해 질문해 주세요."
                ),
            )
            ans = res.text

        return {
            "final_answer": ans,
            "answer": ans,
            "sources": [],
            "low_similarity_notice": "관련 자료의 유사도가 낮아 일반 지식 위주로 답합니다.",
            "web_search_used": False,
        }

    return llm_fallback_node


def _merge_and_renumber_sources(
    datasources: list[str],
    agent_responses: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """복수 과목 출처를 코퍼스 우선·중복 제거 후 `[1]..[n]` 으로 재번호한다."""
    corpus_sources: list[dict[str, Any]] = []
    web_sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    order = [s for s in datasources if s in agent_responses]
    for extra in agent_responses:
        if extra not in order:
            order.append(extra)

    for subj in order:
        resp = agent_responses.get(subj) or {}
        for src in resp.get("sources") or []:
            key = (
                str(src.get("title", "")),
                str(src.get("section", "")),
                str(src.get("url", "")),
            )
            if key in seen:
                continue
            seen.add(key)
            item = {
                "title": src.get("title", ""),
                "url": src.get("url", ""),
                "section": src.get("section", ""),
                "subject": src.get("subject", subj),
                "origin": src.get("origin", "corpus"),
            }
            if item["origin"] == "web":
                web_sources.append(item)
            else:
                corpus_sources.append(item)

    combined = [*corpus_sources, *web_sources]
    return [{**item, "n": idx} for idx, item in enumerate(combined, start=1)]


def make_synthesize_final_node(*, use_llm: bool = True):
    """과목별 서브에이전트 응답을 최종 답변으로 확정·통합하는 노드.

    - 모든 과목이 CRAG 앞단에서 조기 기각(`early_rejected`)된 경우: OOS 폴백 1회 호출로 종료
    - 단일 과목 + 이미 개인화 생성 완료(`is_final_personalized`) + 평가 재시도 아님:
      추가 LLM 호출 없이 그대로 통과 (생성 2회 → 1회 단축, 지연 -47%·비용 -26%)
    - 복수 과목(2~3과목) 또는 평가기 재생성: 맞춤형 System Message + 티어별 토큰 상한으로 통합 생성
    """

    def synthesize_final_answer(state: TutorAgentState) -> dict[str, Any]:
        datasources = state.get("datasources") or []
        responses = state.get("agent_responses") or {}
        question = state.get("question", "")

        # 1) CRAG 앞단 유사도+용어사전 게이트로 모든 과목이 조기 기각된 경우 -> OOS 안내 1회 호출
        if responses and all(bool((r or {}).get("early_rejected")) for r in responses.values()):
            subject = state.get("subject") or (datasources[0] if datasources else "algorithms")
            subject_label = SUBJECT_LABELS.get(subject, subject)
            if not use_llm:
                ans = (
                    f"질문하신 내용은 현재 CS 6과목 학습 범위 밖이며 자료에서 확인되지 않습니다. "
                    f"현재 과목({subject_label}) 관련 CS 개념을 질문해 주시면 자세히 도와드릴게요."
                )
            else:
                res = llm_adapter.invoke_text(
                    system=FALLBACK_OUT_OF_SCOPE_SYSTEM.format(subject_label=subject_label),
                    user_content=question,
                    max_tokens=256,
                    fallback=(
                        f"질문하신 내용은 자료에서 확인되지 않으며 CS 학습 범위 밖입니다. "
                        f"{subject_label} 과목 관련 개념에 대해 질문해 주세요."
                    ),
                )
                ans = res.text
            return {
                "final_answer": ans,
                "answer": ans,
                "sources": [],
                "low_similarity_notice": "관련 자료의 유사도가 낮아 일반 지식 위주로 답합니다.",
                "web_search_used": False,
                "is_out_of_scope": True,
            }

        unified_sources = _merge_and_renumber_sources(datasources, responses)

        any_web = any(bool((r or {}).get("web_search_used")) for r in responses.values())
        notices = [
            (r or {}).get("low_similarity_notice")
            for r in responses.values()
            if (r or {}).get("low_similarity_notice")
        ]
        # 조회한 모든 과목이 저유사도였을 때만 최종 주의문 표시
        final_notice = notices[0] if (responses and len(notices) == len(responses)) else None

        # 2) 단일 과목 단축 경로: generate_subject_answer 가 이미 개인화+티어 상한으로 최종 답변을 생성함
        is_eval_retry = state.get("eval_retry_count", 0) > 0
        if (
            len(responses) == 1
            and not is_eval_retry
            and next(iter(responses.values())).get("is_final_personalized")
        ):
            only = next(iter(responses.values()))
            ans = only.get("answer", "")
            return {
                "final_answer": ans,
                "answer": ans,
                "sources": unified_sources,
                "low_similarity_notice": final_notice,
                "web_search_used": any_web,
            }

        system_msg = state.get("system_message", "")
        feedback = (state.get("user_feedback") or "").strip()
        eval_report = state.get("evaluation_report") or {}
        eval_suggestions = eval_report.get("improvement_suggestions") or []
        max_tokens = state.get("response_max_tokens") or _resolve_response_max_tokens(
            state.get("user_tier", "free")
        )

        if not use_llm:
            sections = []
            for subj in datasources:
                r = responses.get(subj)
                if r and r.get("answer"):
                    sections.append(r["answer"])
            if not sections:
                sections = [r.get("answer", "") for r in responses.values() if r.get("answer")]
            merged_text = "\n\n".join(sections).strip()
            if not merged_text:
                merged_text = (
                    f"[DRY-RUN] level={state.get('level_tier')} "
                    f"datasources={datasources} sources={len(unified_sources)}"
                )
            if feedback:
                merged_text += f"\n\n[반영된 피드백] {feedback}"
            return {
                "final_answer": merged_text,
                "answer": merged_text,
                "sources": unified_sources,
                "low_similarity_notice": final_notice,
                "web_search_used": any_web,
            }

        sub_blocks: list[str] = []
        for subj in datasources:
            r = responses.get(subj) or {}
            if not r:
                continue
            label = r.get("subject_label") or SUBJECT_LABELS.get(subj, subj)
            sub_blocks.append(f"### [{label} ({subj})]\n{r.get('answer', '')}")

        sources_text = "\n".join(
            f"[{s['n']}] ({s['subject']}/{s['origin']}) {s['title']} > {s['section']}"
            for s in unified_sources
        ) or "없음"

        full_system = f"{system_msg}\n\n{SYNTHESIZE_FINAL_INSTRUCTION}".strip()
        user_parts = [
            f"[과목별 서브에이전트 분석]\n{chr(10).join(sub_blocks) or '없음'}",
            f"[통합 출처 목록]\n{sources_text}",
            f"[사용자 질문]\n{question}",
        ]
        if feedback:
            user_parts.append(f"[반드시 반영해야 할 사용자 피드백]\n{feedback}")
        if eval_suggestions and is_eval_retry:
            user_parts.append(
                "[자체 평가 개선 요청 — 이번 재생성에서 반드시 수정]\n"
                + "\n".join(f"- {s}" for s in eval_suggestions)
            )

        res = llm_adapter.invoke_text(
            system=full_system,
            user_content="\n\n".join(user_parts),
            history=state.get("chat_history"),
            max_tokens=max_tokens,
            fallback="\n\n".join(sub_blocks) or "답변을 생성하지 못했습니다.",
        )
        return {
            "final_answer": res.text,
            "answer": res.text,
            "sources": unified_sources,
            "low_similarity_notice": final_notice,
            "web_search_used": any_web,
        }

    return synthesize_final_answer


# =============================================================================
# 3. Master Graph 조립 함수 (`build_tutor_master_graph`)
# =============================================================================

def build_tutor_master_graph(
    *,
    db_factory: Callable[[], ContextManager[Any]] | None = None,
    search_fn: Callable[..., dict[str, Any]] | None = None,
    retrievers: dict[str, SubjectRetriever] | None = None,
    use_llm: bool = True,
    enable_crag: bool | None = None,
    enable_evaluator: bool | None = None,
    enable_hitl: bool | None = None,
    enable_web_search: bool | None = None,
    web_search_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    checkpointer: Any | None = None,
    persist_history: bool = False,
    max_hitl_iterations: int | None = None,
):
    """PostgreSQL RAG DB 모듈화 + 6과목 CRAG + Self-RAG 평가 + HITL Master Graph 를 조립한다."""
    if not HAS_LANGGRAPH:
        raise ImportError("langgraph 패키지가 필요합니다 (`pip install langgraph`).")

    use_hitl = settings.langgraph_enable_hitl if enable_hitl is None else enable_hitl
    # 비-HITL 기본 OFF (지연 -21%·비용 -18%). HITL 지점 2 는 평가 리포트를 사람에게
    # 제시하는 구조이므로 HITL 이 켜지면 평가자를 강제로 켠다.
    use_eval = (
        True
        if use_hitl
        else (settings.langgraph_enable_evaluator if enable_evaluator is None else enable_evaluator)
    )
    max_iter = max_hitl_iterations or settings.langgraph_max_hitl_iterations

    subject_retrievers = (
        retrievers
        if retrievers is not None
        else (
            build_subject_tools(db_factory=db_factory, search_fn=search_fn)
            if (db_factory is not None or search_fn is not None)
            else {subj: None for subj in ALL_SUBJECTS}
        )
    )

    builder = StateGraph(TutorAgentState)

    # 1) 진입 프로파일 체크 + 7단계 진단 + HITL 지점 1
    builder.add_node("entry_profile_check", _make_entry_profile_node(db_factory))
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
        make_confirm_profile_node(enable_hitl=use_hitl, db_factory=db_factory),
    )

    # 2) 수준별 조건부 분기 노드
    builder.add_node("setup_beginner", node_setup_beginner)
    builder.add_node("setup_intermediate", node_setup_intermediate)
    builder.add_node("setup_advanced", node_setup_advanced)

    # 3) Adaptive 다중 도메인 라우터 & 범위 밖 폴백
    builder.add_node("analyze_question", make_analyze_question_node(use_llm=use_llm))
    builder.add_node("llm_fallback", make_llm_fallback_node(use_llm=use_llm))

    # 4) 6개 CS 과목 CRAG 서브에이전트 동적 등록 (Q4 팩토리)
    subject_node_names: list[str] = []
    for subj in ALL_SUBJECTS:
        node_name = f"search_{subj}"
        subject_node_names.append(node_name)
        subgraph = build_subject_crag_subgraph(
            subj,
            retriever=subject_retrievers.get(subj),
            use_llm=use_llm,
            enable_crag=enable_crag,
            enable_web_search=enable_web_search,
            web_search_fn=web_search_fn,
        )
        builder.add_node(node_name, _make_subject_wrapper_node(subj, subgraph))

    # 5) 최종 통합 답변 · Self-RAG 평가 · HITL 지점 2
    builder.add_node("synthesize_final_answer", make_synthesize_final_node(use_llm=use_llm))
    if use_eval:
        builder.add_node("evaluate_answer", make_evaluate_node(use_llm=use_llm))
    if use_hitl:
        builder.add_node("human_review", make_human_review_node(max_iterations=max_iter))
        builder.add_node("rejected", make_rejected_node(max_iterations=max_iter))
    builder.add_node(
        "approved",
        make_approved_node(db_factory=db_factory, persist_history=persist_history),
    )

    # --- 엣지 연결: 진입 → 진단 또는 수준별 직행 ---
    builder.add_edge(START, "entry_profile_check")
    builder.add_conditional_edges(
        "entry_profile_check",
        route_entry_profile,
        {
            "run_diagnosis": "parse_intent",
            "beginner": "setup_beginner",
            "intermediate": "setup_intermediate",
            "advanced": "setup_advanced",
        },
    )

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

    # --- 수준별 노드 → Adaptive 라우터 ---
    builder.add_edge("setup_beginner", "analyze_question")
    builder.add_edge("setup_intermediate", "analyze_question")
    builder.add_edge("setup_advanced", "analyze_question")

    # --- Adaptive 라우터 → 6과목 병렬 Fan-out 또는 범위 밖 폴백 ---
    builder.add_conditional_edges(
        "analyze_question",
        route_datasources,
        [*subject_node_names, "llm_fallback"],
    )
    builder.add_edge("llm_fallback", END)

    # --- 6과목 서브에이전트 병렬 완료 → 최종 답변 통합 ---
    for node_name in subject_node_names:
        builder.add_edge(node_name, "synthesize_final_answer")

    # --- 최종 답변 통합 → 평가 또는 종료 ---
    if use_eval:
        if use_hitl:
            builder.add_edge("synthesize_final_answer", "evaluate_answer")
        else:
            # 비-HITL + 평가자 ON 에서도 CRAG 조기 기각(OOS)은 평가를 건너뛰어 1회 호출 유지
            def route_after_synth(state: TutorAgentState) -> str:
                return "approved" if state.get("is_out_of_scope") else "evaluate_answer"

            builder.add_conditional_edges(
                "synthesize_final_answer",
                route_after_synth,
                {
                    "evaluate_answer": "evaluate_answer",
                    "approved": "approved",
                },
            )

        def route_after_eval(state: TutorAgentState) -> str:
            if use_hitl:
                return "human_review"
            if (
                use_llm
                and not state.get("eval_passed", True)
                and state.get("eval_retry_count", 0) < 2
            ):
                return "regenerate"
            return "approved"

        eval_edges = {"regenerate": "synthesize_final_answer", "approved": "approved"}
        if use_hitl:
            eval_edges["human_review"] = "human_review"

        builder.add_conditional_edges(
            "evaluate_answer",
            route_after_eval,
            eval_edges,
        )
    else:
        builder.add_edge("synthesize_final_answer", "approved")

    # --- HITL 지점 2: 승인 / 반려 피드백 루프 (최대 3회) ---
    if use_hitl:
        builder.add_conditional_edges(
            "human_review",
            route_after_human_review,
            {
                "approved": "approved",
                "rejected": "rejected",
            },
        )
        builder.add_conditional_edges(
            "rejected",
            make_route_after_rejected(max_iterations=max_iter),
            {
                "retry": "analyze_question",
                "stop": "approved",
            },
        )
    builder.add_edge("approved", END)

    # HITL 이 켜졌는데 checkpointer 가 비어 있으면 기본 팩토리에서 자동 준비
    cp = checkpointer if checkpointer is not None else (get_checkpointer() if use_hitl else None)
    return builder.compile(checkpointer=cp)


# =============================================================================
# 4. Langfuse 트레이싱이 포함된 실행 래퍼
# =============================================================================

def run_tutor_agent(
    graph: Any,
    input_payload: dict[str, Any] | Any,
    *,
    thread_id: str | None = None,
    user_id: str | None = None,
    subject: str | None = None,
) -> dict[str, Any]:
    """Master Graph 또는 Resume Command 를 Langfuse 루트 스팬 아래에서 실행한다."""
    config: dict[str, Any] = {}
    if thread_id:
        config["configurable"] = {"thread_id": thread_id}

    tags = ["engine:langgraph"]
    if subject:
        tags.append(f"subject:{subject}")

    with obs.trace_attributes(
        user_id=user_id or "anonymous",
        session_id=thread_id or f"{user_id or 'anon'}:{subject or 'all'}",
        tags=tags,
    ), obs.observe(
        "langgraph.tutor",
        as_type="chain",
        input={"thread_id": thread_id, "subject": subject},
    ) as root:
        result = graph.invoke(input_payload, config=config) if config else graph.invoke(input_payload)
        interrupted = "__interrupt__" in result
        obs.safe_update(
            root,
            output={
                "interrupted": interrupted,
                "datasources": result.get("datasources"),
                "sources": len(result.get("sources") or []),
                "eval_score": (result.get("evaluation_report") or {}).get("total_score"),
            },
        )
        return result
