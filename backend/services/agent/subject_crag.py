"""6개 CS 과목 Corrective RAG 서브그래프 팩토리 (Q4 모듈화 + Q2 조건부 웹검색).

`LAR_04_LangGraph_Legal_Agent.ipynb` 의 도메인별 CRAG 서브에이전트 패턴과
`docs/langgraph/LangGraph_Corrective_RAG_설계.md` 의 이중 `Send` Map-Reduce
및 `Overwrite([])` 라운드 초기화 패턴을 6개 CS 과목 공통 팩토리로 구현한다.

실행 흐름 (과목 1개 기준):
  retrieve_docs (Thread-Safe PostgreSQL SubjectRetriever)
    ─(1차 Send, hit별 병렬)→ grade_single_hit (correct / ambiguous / incorrect)
    → collect_graded_hits (correct→strip, graded_hits=Overwrite([]))
    ─(2차 Send, ambiguous만 병렬)→ refine_single_hit (1~2문장 knowledge strip)
    → collect_refined_knowledge (중복제거·정렬, refined_hits=Overwrite([]))
    ─(조건부 엣지)→
       • strip 0 & rewrite < 1                → rewrite_query → retrieve_docs
       • 어휘미매칭/저유사도/모호 + 웹스위치 ON → web_search_fallback → generate_subject_answer
       • strip 0 또는 저유사도 (스위치 OFF)    → fallback_notice → generate_subject_answer
       • 근거 충분                            → generate_subject_answer → END
"""
from __future__ import annotations

import re
from typing import Any, Callable

from core.config import settings
from services.agent import llm_adapter
from services.agent.prompts import (
    CRAG_GRADER_SYSTEM,
    KNOWLEDGE_REFINER_SYSTEM,
    QUERY_REWRITE_SYSTEM,
    SUBJECT_ANSWER_SYSTEM,
    build_personalized_system_message,
)
from services.agent.state import (
    END,
    HAS_LANGGRAPH,
    START,
    GradeWorkerInput,
    InformationStrip,
    Overwrite,
    RefineWorkerInput,
    RetryPolicy,
    Send,
    StateGraph,
    SubjectCragState,
)
from services.agent.tools import (
    run_subject_retrieval,
    should_trigger_web_search,
    tavily_web_search,
)
from services.indexing.subjects import SUBJECT_LABELS
from services.retrieval.retriever import SubjectRetriever, hits_to_sources

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?다요])\s+")
_FOLLOWUP_CUE_RE = re.compile(
    r"(방금|아까|그거|그것|그건|이거|이것|이건|여기서|거기서|좀 더|더 자세히|예시|예제|왜 그런|그럼|그렇다면)",
    re.IGNORECASE,
)


def _contextualize_query_with_history(
    question: str,
    chat_history: list[dict[str, str]] | None,
) -> str:
    """멀티턴 후속 지시어 질문일 때 직전 사용자 질문의 주제를 검색 쿼리에 보강한다.

    단발 질의(`chat_history` 비어 있음)에는 원문을 그대로 반환해 기준선 검색과 100% 일치시킨다.
    """
    q = (question or "").strip()
    if not q or not chat_history:
        return q
    last_user = next(
        (
            (t.get("content") or "").strip()
            for t in reversed(chat_history)
            if t.get("role") == "user" and (t.get("content") or "").strip()
        ),
        "",
    )
    if not last_user:
        return q
    if _FOLLOWUP_CUE_RE.search(q) or len(q) <= 18:
        return f"{last_user} {q}"
    return q


def _clip_sentences(text: str, max_sentences: int = 2, max_chars: int = 420) -> str:
    clean = " ".join((text or "").split())
    if not clean:
        return ""
    parts = _SENTENCE_SPLIT_RE.split(clean)
    joined = " ".join(parts[:max_sentences]).strip()
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3].rstrip() + "..."
    return joined


def _heuristic_grade(hit: dict[str, Any]) -> tuple[str, float, str]:
    """LLM 미사용(테스트/폴백) 시 코사인 유사도 기반 3단계 등급 분류."""
    sim = float(hit.get("sim") or 0.0)
    min_sim = settings.min_similarity
    if sim >= max(min_sim + 0.12, 0.37):
        return "correct", min(1.0, round(sim + 0.25, 4)), "유사도 기준 충족(correct)"
    if sim >= min_sim:
        return "ambiguous", min(1.0, round(sim + 0.15, 4)), "부분 관련 후보(ambiguous)"
    return "incorrect", max(0.0, round(sim, 4)), "유사도 임계치 미달(incorrect)"


def _hit_to_strip(
    hit: dict[str, Any],
    *,
    subject: str,
    tag: str,
    content: str | None = None,
    relevance_score: float | None = None,
    faithfulness_score: float = 0.9,
    origin: str = "corpus",
) -> InformationStrip:
    return InformationStrip(
        chunk_id=hit.get("id"),
        content=(content if content is not None else hit.get("content", "")).strip(),
        source=hit.get("title", ""),
        section_path=hit.get("section_path", ""),
        url=hit.get("url", ""),
        subject=subject,
        tag=tag,  # type: ignore[typeddict-item]
        relevance_score=round(
            float(
                relevance_score
                if relevance_score is not None
                else hit.get("relevance_score", hit.get("sim", 0.0)) or 0.0
            ),
            4,
        ),
        faithfulness_score=round(float(faithfulness_score), 4),
        origin=origin,  # type: ignore[typeddict-item]
    )


def _dedupe_and_rank_strips(
    strips: list[InformationStrip],
    max_items: int,
) -> list[InformationStrip]:
    """중복 지식 조각을 제거하고 코퍼스 `correct` 우선 → 관련도 순으로 정렬한다."""
    tag_priority = {"correct": 0, "ambiguous_refined": 1, "web_supplement": 2}
    deduped: list[InformationStrip] = []
    seen: set[tuple[Any, ...]] = set()
    for st in strips:
        text = (st.get("content") or "").strip()
        if not text:
            continue
        key = (st.get("chunk_id"), st.get("source", ""), text[:80].lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(st)

    deduped.sort(
        key=lambda s: (
            tag_priority.get(s.get("tag", "ambiguous_refined"), 9),
            -float(s.get("relevance_score", 0.0)),
        )
    )
    return deduped[:max_items]


def build_subject_crag_nodes(
    subject: str,
    *,
    retriever: SubjectRetriever | None = None,
    use_llm: bool = True,
    enable_crag: bool | None = None,
    enable_web_search: bool | None = None,
    web_search_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    max_rewrites: int = 1,
) -> dict[str, Callable[..., Any]]:
    """단일 과목 CRAG 서브그래프의 노드·라우터 함수 묶음을 생성한다 (테스트·그래프 공용)."""
    if subject not in SUBJECT_LABELS:
        raise ValueError(f"지원하지 않는 CS 과목: {subject!r}")
    subject_label = SUBJECT_LABELS[subject]

    def _crag_on() -> bool:
        return settings.langgraph_enable_crag if enable_crag is None else enable_crag

    def _web_on() -> bool:
        return settings.langgraph_enable_web_search if enable_web_search is None else enable_web_search

    # ------------------------------------------------------------------ 1. 검색
    def retrieve_docs(state: SubjectCragState) -> dict[str, Any]:
        raw_query = state.get("active_query") or state.get("question", "")
        if state.get("rewrite_attempts", 0) == 0:
            query = _contextualize_query_with_history(raw_query, state.get("chat_history"))
        else:
            query = raw_query
        k = state.get("retrieval_top_k") or settings.top_k
        res = run_subject_retrieval(retriever, query, subject, k=k)
        return {
            "subject": subject,
            "active_query": query,
            "retrieved_hits": res.hits,
            "max_sim": res.max_sim,
            "glossary_route": res.glossary_route,
            "glossary_terms": res.glossary_terms,
            "glossary_reason": res.glossary_reason,
            "expanded_query": res.expanded_query,
            "below_threshold": res.below_threshold,
            "early_rejected": False,
            "is_final_personalized": False,
            "web_search_used": bool(state.get("web_search_used", False)),
            "web_search_reasons": list(state.get("web_search_reasons") or []),
        }

    def _is_early_oos(state: SubjectCragState) -> bool:
        """검색 유사도 임계치 미달 + 용어사전 기각/스킵이면 CRAG 채점·정제 전 조기 차단.

        근거 (docs/langgraph/평가_2026-11-27.md §10):
          하드코딩 OOS 키워드 목록에 없는 범위 밖 질문이 탭 과목 CRAG 를 끝까지 돌아
          11~18회 LLM 호출을 낭비했다. classic(chain.py:55) 과 같은 유사도 게이트를
          CRAG 앞단에 두어 LLM 0회로 즉시 기각 경로로 보낸다.
        """
        return (
            bool(state.get("below_threshold", False))
            and state.get("glossary_route") in ("skip", "abstain")
            and not state.get("web_search_used", False)
        )

    def _can_use_web_fallback() -> bool:
        return _web_on() and (bool(settings.tavily_api_key) or web_search_fn is not None)

    # --------------------------------------------------------- 2. 1차 Send 팬아웃
    def distribute_hits_for_grading(state: SubjectCragState):
        if _is_early_oos(state):
            if _can_use_web_fallback():
                return "web_search_fallback"
            return "early_oos_reject"
        hits = state.get("retrieved_hits") or []
        if not hits or not _crag_on():
            return "collect_graded_hits"
        return [
            Send(
                "grade_single_hit",
                GradeWorkerInput(
                    question=state.get("question", ""),
                    subject=subject,
                    level_tier=state.get("level_tier", "intermediate"),
                    hit=h,
                ),
            )
            for h in hits
        ]

    def early_oos_reject(state: SubjectCragState) -> dict[str, Any]:
        """범위 밖 조기 차단 노드 — 채점·정제·재작성·과목 생성을 모두 건너뛴다 (LLM 0회)."""
        hits = state.get("retrieved_hits") or []
        return {
            "knowledge_strips": [],
            "ambiguous_hits": [],
            "grade_counts": {"correct": 0, "ambiguous": 0, "incorrect": len(hits)},
            "graded_hits": Overwrite([]),
            "refined_hits": Overwrite([]),
            "early_rejected": True,
            "is_final_personalized": False,
            "low_similarity_notice": "관련 자료의 유사도가 낮아 일반 지식 위주로 답합니다.",
            "node_answer": "",
            "node_sources": [],
        }

    def grade_single_hit(worker_state: GradeWorkerInput) -> dict[str, Any]:
        hit = dict(worker_state.get("hit") or {})
        question = worker_state.get("question", "")
        if not use_llm:
            grade, rel, reason = _heuristic_grade(hit)
        else:
            snippet = (hit.get("content") or "")[:900]
            prompt = (
                f"[과목] {subject_label} ({subject})\n"
                f"[질문] {question}\n"
                f"[문서 제목] {hit.get('title', '')} > {hit.get('section_path', '')}\n"
                f"[청크 본문]\n{snippet}"
            )
            res = llm_adapter.invoke_json(
                system=CRAG_GRADER_SYSTEM,
                user_content=prompt,
                max_tokens=180,
                default=None,
            )
            if res.ok and isinstance(res.data, dict) and res.data.get("grade") in (
                "correct",
                "ambiguous",
                "incorrect",
            ):
                grade = str(res.data["grade"])
                try:
                    rel = max(0.0, min(1.0, float(res.data.get("relevance_score", hit.get("sim", 0.5)))))
                except (TypeError, ValueError):
                    rel = float(hit.get("sim") or 0.5)
                reason = str(res.data.get("reason", ""))
            else:
                grade, rel, reason = _heuristic_grade(hit)

        return {
            "graded_hits": [
                {
                    **hit,
                    "grade": grade,
                    "relevance_score": rel,
                    "grade_reason": reason,
                }
            ]
        }

    # -------------------------------------------------- 3. 1차 집계 + Overwrite([])
    def collect_graded_hits(state: SubjectCragState) -> dict[str, Any]:
        graded = list(state.get("graded_hits") or [])
        # CRAG 비활성화 모드에서는 임계치 통과 히트를 바로 correct 로 승격
        if not _crag_on():
            hits = state.get("retrieved_hits") or []
            strips = [
                _hit_to_strip(h, subject=subject, tag="correct")
                for h in hits
                if float(h.get("sim") or 0.0) >= settings.min_similarity
            ]
            return {
                "knowledge_strips": strips,
                "ambiguous_hits": [],
                "grade_counts": {
                    "correct": len(strips),
                    "ambiguous": 0,
                    "incorrect": max(0, len(hits) - len(strips)),
                },
                "graded_hits": Overwrite([]),
            }

        counts = {"correct": 0, "ambiguous": 0, "incorrect": 0}
        correct_strips: list[InformationStrip] = []
        ambiguous_hits: list[dict[str, Any]] = []

        for item in graded:
            g = item.get("grade", "incorrect")
            if g not in counts:
                g = "incorrect"
            counts[g] += 1
            if g == "correct":
                correct_strips.append(
                    _hit_to_strip(
                        item,
                        subject=subject,
                        tag="correct",
                        relevance_score=item.get("relevance_score"),
                    )
                )
            elif g == "ambiguous":
                ambiguous_hits.append(item)

        return {
            "knowledge_strips": correct_strips,
            "ambiguous_hits": ambiguous_hits,
            "grade_counts": counts,
            # 재검색 2라운드 시 이전 라운드 graded_hits 가 operator.add 로 누적되지 않도록 초기화
            "graded_hits": Overwrite([]),
        }

    # --------------------------------------------------------- 4. 2차 Send 팬아웃
    def distribute_hits_for_refining(state: SubjectCragState):
        ambiguous = state.get("ambiguous_hits") or []
        if not ambiguous:
            return "collect_refined_knowledge"
        return [
            Send(
                "refine_single_hit",
                RefineWorkerInput(
                    question=state.get("question", ""),
                    subject=subject,
                    level_tier=state.get("level_tier", "intermediate"),
                    hit=h,
                ),
            )
            for h in ambiguous
        ]

    def refine_single_hit(worker_state: RefineWorkerInput) -> dict[str, Any]:
        hit = dict(worker_state.get("hit") or {})
        question = worker_state.get("question", "")
        if not use_llm:
            strip_text = _clip_sentences(hit.get("content", ""), max_sentences=2)
            faith = 0.88
        else:
            prompt = (
                f"[질문] {question}\n"
                f"[문서] {hit.get('title', '')} > {hit.get('section_path', '')}\n"
                f"[본문]\n{(hit.get('content') or '')[:1000]}"
            )
            res = llm_adapter.invoke_json(
                system=KNOWLEDGE_REFINER_SYSTEM,
                user_content=prompt,
                max_tokens=220,
                default=None,
            )
            if res.ok and isinstance(res.data, dict):
                strip_text = str(res.data.get("strip", "")).strip()
                try:
                    faith = max(0.0, min(1.0, float(res.data.get("faithfulness_score", 0.85))))
                except (TypeError, ValueError):
                    faith = 0.85
            else:
                strip_text = _clip_sentences(hit.get("content", ""), max_sentences=2)
                faith = 0.82

        if not strip_text:
            return {"refined_hits": []}

        return {
            "refined_hits": [
                _hit_to_strip(
                    hit,
                    subject=subject,
                    tag="ambiguous_refined",
                    content=strip_text,
                    relevance_score=hit.get("relevance_score", hit.get("sim", 0.4)),
                    faithfulness_score=faith,
                )
            ]
        }

    # -------------------------------------------------- 5. 2차 집계 + Overwrite([])
    def collect_refined_knowledge(state: SubjectCragState) -> dict[str, Any]:
        base_strips = list(state.get("knowledge_strips") or [])
        refined = list(state.get("refined_hits") or [])
        k = state.get("retrieval_top_k") or settings.top_k
        merged = _dedupe_and_rank_strips([*base_strips, *refined], max_items=k)
        return {
            "knowledge_strips": merged,
            "ambiguous_hits": [],
            "refined_hits": Overwrite([]),
        }

    # -------------------------------------------------- 6. 재작성 / 조건부 웹검색 분기
    def route_after_refine(
        state: SubjectCragState,
    ) -> str:
        strips = state.get("knowledge_strips") or []
        attempts = state.get("rewrite_attempts", 0)
        counts = state.get("grade_counts") or {}

        # (1) 유효 근거 0건이면 먼저 코퍼스 쿼리 재작성을 1회 시도
        if not strips and attempts < max_rewrites and state.get("question"):
            return "rewrite_query"

        # (2) Q2 확정: 스위치 ON 상태에서 어휘미매칭·저유사도·모호질문이면 선택적 웹검색 슬롯 트리거
        if not state.get("web_search_used"):
            decision = should_trigger_web_search(
                enabled=_web_on(),
                has_custom_search_fn=web_search_fn is not None,
                glossary_route=state.get("glossary_route", "disabled"),
                max_sim=float(state.get("max_sim") or 0.0),
                knowledge_strips=strips,
                ambiguous_count=int(counts.get("ambiguous", 0)),
                correct_count=int(counts.get("correct", 0)),
            )
            if decision.should_search:
                return "web_search_fallback"

        # (3) 근거가 비었거나 유사도 미달이면 공지 부착 후 생성
        if not strips or state.get("below_threshold", False):
            return "fallback_notice"

        return "generate_subject_answer"

    def rewrite_query(state: SubjectCragState) -> dict[str, Any]:
        q = state.get("question", "")
        feedback = (state.get("user_feedback") or "").strip()
        strategy_hint = {
            "basic_definition": "definition overview concept",
            "balanced_application": "mechanism algorithm comparison",
            "deep_tradeoff": "complexity tradeoff architecture optimization",
        }.get(state.get("retrieval_strategy", "balanced_application"), "")

        if use_llm:
            prompt = (
                f"[과목] {subject_label} ({subject})\n"
                f"[원래 질문] {q}\n"
                f"[이전 검색 전략] {strategy_hint}\n"
                f"[사용자 피드백] {feedback or '없음'}"
            )
            res = llm_adapter.invoke_json(
                system=QUERY_REWRITE_SYSTEM,
                user_content=prompt,
                max_tokens=160,
                default=None,
            )
            if res.ok and isinstance(res.data, dict) and res.data.get("rewritten_query"):
                rewritten = str(res.data["rewritten_query"]).strip()
            else:
                rewritten = f"{q} {feedback} ({subject_label} {strategy_hint})".strip()
        else:
            rewritten = f"{q} {feedback} ({subject_label} {strategy_hint})".strip()

        return {
            "active_query": rewritten,
            "rewrite_attempts": state.get("rewrite_attempts", 0) + 1,
        }

    def web_search_fallback(state: SubjectCragState) -> dict[str, Any]:
        counts = state.get("grade_counts") or {}
        decision = should_trigger_web_search(
            enabled=_web_on(),
            has_custom_search_fn=web_search_fn is not None,
            glossary_route=state.get("glossary_route", "disabled"),
            max_sim=float(state.get("max_sim") or 0.0),
            knowledge_strips=state.get("knowledge_strips") or [],
            ambiguous_count=int(counts.get("ambiguous", 0)),
            correct_count=int(counts.get("correct", 0)),
        )
        query = state.get("active_query") or state.get("question", "")
        searcher = web_search_fn or tavily_web_search
        web_hits = searcher(query)
        existing = list(state.get("knowledge_strips") or [])
        web_strips = [
            _hit_to_strip(
                h,
                subject=subject,
                tag="web_supplement",
                content=_clip_sentences(h.get("content", ""), max_sentences=3, max_chars=520),
                relevance_score=h.get("sim", 0.55),
                faithfulness_score=0.85,
                origin="web",
            )
            for h in web_hits
        ]
        k = state.get("retrieval_top_k") or settings.top_k
        merged = _dedupe_and_rank_strips([*existing, *web_strips], max_items=k + 2)
        notice = (
            "코퍼스 근거가 부족해 외부 웹 보조 자료를 함께 참고했습니다."
            if web_strips
            else "관련 자료의 유사도가 낮아 일반 지식 위주로 답합니다."
        )
        return {
            "knowledge_strips": merged,
            "web_search_used": bool(web_strips),
            "web_search_reasons": decision.reasons,
            "low_similarity_notice": notice,
        }

    def fallback_notice(state: SubjectCragState) -> dict[str, Any]:
        return {
            "low_similarity_notice": "관련 자료의 유사도가 낮아 일반 지식 위주로 답합니다.",
        }

    # -------------------------------------------------- 7. 과목별 근거 답변 생성
    def generate_subject_answer(state: SubjectCragState) -> dict[str, Any]:
        strips = list(state.get("knowledge_strips") or [])
        if strips:
            node_sources = [
                {
                    "n": i,
                    "title": s.get("source", ""),
                    "url": s.get("url", ""),
                    "section": s.get("section_path", ""),
                    "subject": subject,
                    "origin": s.get("origin", "corpus"),
                    "tag": s.get("tag", "correct"),
                }
                for i, s in enumerate(strips, start=1)
            ]
            context = "\n\n".join(
                f"[{i}] ({s.get('origin', 'corpus')}) {s.get('source', '')} > "
                f"{s.get('section_path', '')}\n{s.get('content', '')}"
                for i, s in enumerate(strips, start=1)
            )
        else:
            raw_hits = state.get("retrieved_hits") or []
            node_sources = hits_to_sources(raw_hits, subject=subject)
            context = "검증된 코퍼스 근거 없음"

        question = state.get("question", "")
        feedback = (state.get("user_feedback") or "").strip()
        single_mode = bool(state.get("single_subject_mode", False))
        level_tier = state.get("level_tier", "intermediate")
        max_tokens = (
            int(state.get("response_max_tokens") or settings.free_max_tokens)
            if single_mode
            else settings.free_max_tokens
        )

        if not use_llm:
            level_prefix = f"[{level_tier}] " if single_mode else ""
            if strips:
                bullets = "\n".join(
                    f"- {s.get('source', '')}: {_clip_sentences(s.get('content', ''), 1, 180)} [{i}]"
                    for i, s in enumerate(strips[:3], start=1)
                )
                ans = f"{level_prefix}[{subject_label}] 근거 요약:\n{bullets}"
            else:
                ans = f"{level_prefix}[{subject_label}] 자료에서 확인되지 않음 — 일반 지식 기반 안내가 필요합니다."
            if single_mode and feedback:
                ans += f"\n\n[반영된 피드백] {feedback}"
            return {
                "node_answer": ans,
                "node_sources": node_sources,
                "is_final_personalized": single_mode,
            }

        if single_mode:
            # 단일 과목 단축 경로 (평가_2026-11-27.md §10):
            # 개인화 시스템 메시지와 티어별 토큰 상한을 과목 답변 단계로 내려 생성을 1회로 합친다.
            sys_prompt = state.get("system_message") or build_personalized_system_message(
                {**state, "subject": subject}
            )
            user_parts = [
                f"[참고 자료]\n{context}",
                f"[질문]\n{question}",
            ]
            if state.get("web_search_used"):
                user_parts.append(
                    "[웹 보조 자료 안내] 외부 웹 보조 자료(origin=web)가 포함되어 있습니다. "
                    "코퍼스 근거를 우선하되 웹 출처임을 짧게 구분해 표기하세요."
                )
            if feedback:
                user_parts.append(f"[반드시 반영해야 할 사용자 피드백]\n{feedback}")
            user_prompt = "\n\n".join(user_parts)
        else:
            sys_prompt = SUBJECT_ANSWER_SYSTEM.format(subject_label=subject_label)
            user_prompt = (
                f"[검증된 근거 조각]\n{context}\n\n"
                f"[사용자 질문]\n{question}"
                + (f"\n\n[이전 피드백]\n{feedback}" if feedback else "")
            )

        res = llm_adapter.invoke_text(
            system=sys_prompt,
            user_content=user_prompt,
            history=state.get("chat_history") if single_mode else None,
            max_tokens=max_tokens,
            fallback=f"[{subject_label}] 응답 생성 중 오류가 발생했습니다.",
        )
        return {
            "node_answer": res.text,
            "node_sources": node_sources,
            "is_final_personalized": single_mode,
        }

    return {
        "retrieve_docs": retrieve_docs,
        "distribute_hits_for_grading": distribute_hits_for_grading,
        "early_oos_reject": early_oos_reject,
        "grade_single_hit": grade_single_hit,
        "collect_graded_hits": collect_graded_hits,
        "distribute_hits_for_refining": distribute_hits_for_refining,
        "refine_single_hit": refine_single_hit,
        "collect_refined_knowledge": collect_refined_knowledge,
        "route_after_refine": route_after_refine,
        "rewrite_query": rewrite_query,
        "web_search_fallback": web_search_fallback,
        "fallback_notice": fallback_notice,
        "generate_subject_answer": generate_subject_answer,
    }


def build_subject_crag_subgraph(
    subject: str,
    *,
    retriever: SubjectRetriever | None = None,
    use_llm: bool = True,
    enable_crag: bool | None = None,
    enable_web_search: bool | None = None,
    web_search_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    max_rewrites: int = 1,
):
    """6개 CS 과목 중 하나에 대한 Corrective RAG 서브그래프를 컴파일한다 (Q4 팩토리)."""
    if not HAS_LANGGRAPH:
        raise ImportError("langgraph 패키지가 필요합니다 (`pip install langgraph`).")

    nodes = build_subject_crag_nodes(
        subject,
        retriever=retriever,
        use_llm=use_llm,
        enable_crag=enable_crag,
        enable_web_search=enable_web_search,
        web_search_fn=web_search_fn,
        max_rewrites=max_rewrites,
    )

    builder = StateGraph(SubjectCragState)
    retry = RetryPolicy(max_attempts=3)

    builder.add_node("retrieve_docs", nodes["retrieve_docs"])
    builder.add_node("early_oos_reject", nodes["early_oos_reject"])
    builder.add_node("grade_single_hit", nodes["grade_single_hit"], retry_policy=retry)
    builder.add_node("collect_graded_hits", nodes["collect_graded_hits"])
    builder.add_node("refine_single_hit", nodes["refine_single_hit"], retry_policy=retry)
    builder.add_node("collect_refined_knowledge", nodes["collect_refined_knowledge"])
    builder.add_node("rewrite_query", nodes["rewrite_query"])
    builder.add_node("web_search_fallback", nodes["web_search_fallback"])
    builder.add_node("fallback_notice", nodes["fallback_notice"])
    builder.add_node("generate_subject_answer", nodes["generate_subject_answer"])

    builder.add_edge(START, "retrieve_docs")
    builder.add_conditional_edges(
        "retrieve_docs",
        nodes["distribute_hits_for_grading"],
        ["grade_single_hit", "collect_graded_hits", "early_oos_reject", "web_search_fallback"],
    )
    builder.add_edge("early_oos_reject", END)
    builder.add_edge("grade_single_hit", "collect_graded_hits")

    builder.add_conditional_edges(
        "collect_graded_hits",
        nodes["distribute_hits_for_refining"],
        ["refine_single_hit", "collect_refined_knowledge"],
    )
    builder.add_edge("refine_single_hit", "collect_refined_knowledge")

    builder.add_conditional_edges(
        "collect_refined_knowledge",
        nodes["route_after_refine"],
        {
            "rewrite_query": "rewrite_query",
            "web_search_fallback": "web_search_fallback",
            "fallback_notice": "fallback_notice",
            "generate_subject_answer": "generate_subject_answer",
        },
    )
    builder.add_edge("rewrite_query", "retrieve_docs")
    builder.add_edge("web_search_fallback", "generate_subject_answer")
    builder.add_edge("fallback_notice", "generate_subject_answer")
    builder.add_edge("generate_subject_answer", END)

    return builder.compile()
