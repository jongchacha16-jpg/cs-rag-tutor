"""PostgreSQL RAG DB 모듈화 및 LangGraph 멀티에이전트 아키텍처 통합 단위 테스트.

검증 범위:
1. Repository & Thread-Safe `SubjectRetriever` 6과목 병렬 세션 격리
2. 안 A LLM 어댑터 JSON 추출 파서
3. Adaptive 다중 도메인 라우터 (단일 과목 / 복수 과목 비교 / 범위 밖)
4. 6과목 CRAG 서브그래프 팩토리: 이중 `Send` Map-Reduce + `Overwrite([])` 라운드 초기화
5. Q2 조건부 외부 웹 검색 슬롯 (스위치 OFF/ON + 어휘미매칭·저유사도·모호질문 트리거)
6. Self-RAG + 6축 평가기 결정론적 `THRESHOLDS` 및 `judge_error` 오류 격리
7. Q3 HITL 2개 지점 (`interrupt()` + `Command(resume=...)` + `InMemorySaver`)
8. Master Graph 병렬 Fan-out, X-Ray Mermaid 시각화, FastAPI `/agent/graph` 엔드포인트
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from core.config import settings
from db.repositories import ProfileRepository
from services.agent import llm_adapter
from services.agent.evaluator import THRESHOLDS, compute_deterministic_pass, evaluate_answer
from services.agent.graph import ALL_SUBJECTS, build_tutor_master_graph, detect_subjects_by_rules
from services.agent.hitl import get_checkpointer
from services.agent.profile_graph import build_diagnosis_graph
from services.agent.state import Command, HAS_LANGGRAPH
from services.agent.subject_crag import build_subject_crag_subgraph
from services.agent.tools import should_trigger_web_search
from services.retrieval.retriever import SubjectRetriever, all_subject_retrievers


# =============================================================================
# 1. Thread-Safe Repository & SubjectRetriever 테스트
# =============================================================================

def test_subject_retrievers_isolate_sessions_across_6_parallel_threads():
    """6개 CS 과목이 병렬 스레드에서 동시 검색할 때 워커마다 독립 DB 세션을 연다."""
    opened_session_ids: list[int] = []
    closed_session_ids: list[int] = []
    lock = threading.Lock()
    counter = {"n": 0}

    @contextmanager
    def fake_session_scope():
        with lock:
            counter["n"] += 1
            sid = counter["n"]
            opened_session_ids.append(sid)
        session = SimpleNamespace(session_id=sid)
        try:
            yield session
        finally:
            with lock:
                closed_session_ids.append(sid)

    seen_by_subject: dict[str, int] = {}

    def fake_search(db, query, subject, k=6):
        with lock:
            seen_by_subject[subject] = db.session_id
        return {
            "hits": [
                {
                    "id": hash(subject) % 10000,
                    "title": f"{subject}-doc",
                    "url": f"https://example.com/{subject}",
                    "section_path": "Overview",
                    "content": f"Content for {subject}: {query}",
                    "sim": 0.62,
                }
            ],
            "max_sim": 0.62,
            "glossary_route": "alias_exact",
            "glossary_terms": [subject],
            "glossary_reason": "",
            "expanded_query": f"{query} {subject}",
            "below_threshold": False,
        }

    retrievers = all_subject_retrievers(db_factory=fake_session_scope, search_fn=fake_search)
    assert set(retrievers.keys()) == set(ALL_SUBJECTS)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {
            subj: pool.submit(ret.retrieve, "CS 개념 비교", 4)
            for subj, ret in retrievers.items()
        }
        results = {subj: fut.result() for subj, fut in futures.items()}

    assert len(opened_session_ids) == 6
    assert len(set(opened_session_ids)) == 6
    assert set(closed_session_ids) == set(opened_session_ids)
    assert len(set(seen_by_subject.values())) == 6
    for subj, res in results.items():
        assert res.subject == subj
        assert res.max_sim == 0.62
        assert res.sources[0]["subject"] == subj


def test_profile_repository_save_and_restore_diagnosis():
    """`ProfileRepository` 가 `profile_meta` 에 진단 결과를 저장하고 `remember_profile` 로 복원한다."""
    store: dict[str, SimpleNamespace] = {}

    class FakeProfileDB:
        def get(self, model, pk):
            return store.get(pk)

        def add(self, obj):
            store[obj.user_id] = obj

        def commit(self):
            pass

    db = FakeProfileDB()
    ProfileRepository.save_diagnosis(
        db,
        "u-diag",
        {"remember_profile": True, "background": "전공자", "difficulty": 3, "level_tier": "intermediate"},
        subject="algorithms",
    )
    restored = ProfileRepository.get_diagnosis(db, "u-diag")
    assert restored is not None
    assert restored["background"] == "전공자"
    assert restored["difficulty"] == 3
    assert store["u-diag"].levels["algorithms"] == "intermediate"


# =============================================================================
# 2. 안 A LLM 어댑터 JSON 추출 파서 테스트
# =============================================================================

@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"grade": "correct", "relevance_score": 0.9}', {"grade": "correct", "relevance_score": 0.9}),
        ('설명입니다:\n```json\n{"datasources": ["os", "algorithms"]}\n```', {"datasources": ["os", "algorithms"]}),
        ('prefix {"a": 1, "b": "ok"} suffix', {"a": 1, "b": "ok"}),
        ("not json at all", None),
        ("", None),
    ],
)
def test_parse_json_response_variants(raw, expected):
    assert llm_adapter.parse_json_response(raw) == expected


# =============================================================================
# 3. Adaptive 다중 도메인 라우터 테스트
# =============================================================================

def test_adaptive_router_single_multi_and_out_of_scope():
    ds1, strat1, _ = detect_subjects_by_rules("퀵정렬의 최악 시간복잡도는?", default_subject="algorithms")
    assert ds1 == ["algorithms"]
    assert strat1 == "single_subject"

    ds2, strat2, _ = detect_subjects_by_rules(
        "운영체제 스케줄링과 자료구조 우선순위 큐의 관계는?", default_subject="os"
    )
    assert strat2 == "multi_subject_compare"
    assert set(ds2) == {"os", "algorithms"}

    ds3, strat3, _ = detect_subjects_by_rules("오늘 점심 메뉴 추천해줘", default_subject="algorithms")
    assert ds3 == ["llm_fallback"]
    assert strat3 == "llm_fallback"


# =============================================================================
# 4. Q2 조건부 외부 웹 검색 슬롯 정책 테스트
# =============================================================================

def test_web_search_trigger_respects_switch_and_three_conditions():
    # 스위치 OFF -> 조건이 다 걸려도 절대 트리거되지 않음
    off = should_trigger_web_search(
        enabled=False,
        has_custom_search_fn=True,
        glossary_route="abstain",
        max_sim=0.10,
        knowledge_strips=[],
    )
    assert off.should_search is False

    # 스위치 ON + 코퍼스/용어사전 충분 -> 트리거되지 않음 (코퍼스 보호)
    healthy = should_trigger_web_search(
        enabled=True,
        has_custom_search_fn=True,
        glossary_route="alias_exact",
        max_sim=0.65,
        knowledge_strips=[{"content": "Quicksort O(n log n)"}],
        ambiguous_count=0,
        correct_count=1,
    )
    assert healthy.should_search is False

    # 조건 1: 어휘문서 미매칭(abstain)
    c1 = should_trigger_web_search(
        enabled=True,
        has_custom_search_fn=True,
        glossary_route="abstain",
        max_sim=0.40,
        knowledge_strips=[{"content": "partial"}],
        correct_count=1,
    )
    assert c1.should_search is True
    assert any("glossary_miss" in r for r in c1.reasons)

    # 조건 2: 낮은 유사도
    c2 = should_trigger_web_search(
        enabled=True,
        has_custom_search_fn=True,
        glossary_route="semantic",
        max_sim=0.18,
        knowledge_strips=[{"content": "weak"}],
        correct_count=1,
    )
    assert c2.should_search is True
    assert any("low_similarity" in r for r in c2.reasons)

    # 조건 3: 모호한 질문 (correct=0, ambiguous>0)
    c3 = should_trigger_web_search(
        enabled=True,
        has_custom_search_fn=True,
        glossary_route="semantic",
        max_sim=0.30,
        knowledge_strips=[{"content": "refined"}],
        ambiguous_count=2,
        correct_count=0,
    )
    assert c3.should_search is True
    assert any("ambiguous_query" in r for r in c3.reasons)


# =============================================================================
# 5. 과목별 CRAG 이중 Send Map-Reduce + Overwrite([]) + 조건부 웹검색 통합 테스트
# =============================================================================

@pytest.mark.skipif(not HAS_LANGGRAPH, reason="langgraph 미설치")
def test_subject_crag_dual_send_overwrite_and_rewrite_loop():
    """1라운드(전부 incorrect) -> rewrite_query -> 2라운드(correct+ambiguous)에서 Overwrite([]) 검증."""
    calls = {"n": 0}

    @contextmanager
    def dummy_scope():
        yield None

    def round_search(db, query, subject, k=6):
        calls["n"] += 1
        if calls["n"] == 1:
            # 1라운드: 용어사전은 semantic 매칭됐으나 검색 히트가 모두 임계치 미만(오해결 케이스)
            # -> 조기 OOS 차단되지 않고 CRAG 채점(incorrect) -> strip 0건 -> rewrite_query 트리거
            return {
                "hits": [
                    {"id": 101, "title": "Noise", "url": "u1", "section_path": "S", "content": "Unrelated.", "sim": 0.12},
                ],
                "max_sim": 0.12,
                "glossary_route": "semantic",
                "glossary_terms": ["Sorting algorithm"],
                "glossary_reason": "",
                "expanded_query": "피벗으로 나누는 정렬 Sorting algorithm",
                "below_threshold": True,
            }
        # 2라운드: correct 1건 + ambiguous 1건 + incorrect 1건
        return {
            "hits": [
                {"id": 201, "title": "Quicksort", "url": "u2", "section_path": "Complexity",
                 "content": "Quicksort has average O(n log n) and worst O(n^2) time complexity.", "sim": 0.65},
                {"id": 202, "title": "Sorting algorithm", "url": "u3", "section_path": "Comparison",
                 "content": "Comparison sorts require O(n log n) comparisons. Quicksort is in-place.", "sim": 0.29},
                {"id": 203, "title": "Noise2", "url": "u4", "section_path": "S", "content": "Irrelevant.", "sim": 0.11},
            ],
            "max_sim": 0.65,
            "glossary_route": "alias_exact",
            "glossary_terms": ["Quicksort"],
            "glossary_reason": "",
            "expanded_query": "퀵정렬 Quicksort",
            "below_threshold": False,
        }

    retriever = SubjectRetriever("algorithms", db_factory=dummy_scope, search_fn=round_search)
    subgraph = build_subject_crag_subgraph(
        "algorithms",
        retriever=retriever,
        use_llm=False,
        enable_crag=True,
        enable_web_search=False,
    )

    out = subgraph.invoke({"question": "피벗으로 나누는 정렬", "subject": "algorithms", "retrieval_top_k": 5})

    assert calls["n"] == 2
    assert out["rewrite_attempts"] == 1
    # Overwrite([]) 덕분에 1라운드의 incorrect(id=101)가 2라운드 grade_counts 에 오염되지 않는다
    assert out["grade_counts"] == {"correct": 1, "ambiguous": 1, "incorrect": 1}
    assert out["graded_hits"] == []
    assert out["refined_hits"] == []
    tags = [s["tag"] for s in out["knowledge_strips"]]
    assert tags == ["correct", "ambiguous_refined"]
    assert out["web_search_used"] is False


@pytest.mark.skipif(not HAS_LANGGRAPH, reason="langgraph 미설치")
def test_subject_crag_triggers_optional_web_search_only_when_switch_on():
    """어휘미매칭 + 저유사도 상황에서 웹검색 스위치 ON 일 때만 보조 웹 근거를 추가한다."""
    web_calls = {"n": 0}

    @contextmanager
    def dummy_scope():
        yield None

    def weak_search(db, query, subject, k=6):
        return {
            "hits": [{"id": 1, "title": "Weak", "url": "u", "section_path": "S", "content": "weak", "sim": 0.14}],
            "max_sim": 0.14,
            "glossary_route": "abstain",
            "glossary_terms": [],
            "glossary_reason": "miss",
            "expanded_query": None,
            "below_threshold": True,
        }

    def fake_web(query: str):
        web_calls["n"] += 1
        return [
            {
                "id": -1001,
                "title": "Modern Raft Consensus",
                "url": "https://raft.github.io",
                "section_path": "Web Search",
                "content": "Raft is a consensus algorithm designed to be easy to understand.",
                "sim": 0.72,
                "origin": "web",
            }
        ]

    retriever = SubjectRetriever("os", db_factory=dummy_scope, search_fn=weak_search)

    # 1) 스위치 OFF -> 웹 검색 미호출
    sub_off = build_subject_crag_subgraph(
        "os", retriever=retriever, use_llm=False, enable_web_search=False, web_search_fn=fake_web
    )
    out_off = sub_off.invoke({"question": "Raft 합의 알고리즘이란?", "subject": "os"})
    assert web_calls["n"] == 0
    assert out_off["web_search_used"] is False
    assert out_off["low_similarity_notice"] is not None

    # 2) 스위치 ON -> 어휘미매칭+저유사도+0스트립으로 웹 검색 1회 발동
    sub_on = build_subject_crag_subgraph(
        "os", retriever=retriever, use_llm=False, enable_web_search=True, web_search_fn=fake_web
    )
    out_on = sub_on.invoke({"question": "Raft 합의 알고리즘이란?", "subject": "os"})
    assert web_calls["n"] == 1
    assert out_on["web_search_used"] is True
    assert any(s.get("origin") == "web" for s in out_on["knowledge_strips"])
    assert any(s.get("origin") == "web" for s in out_on["node_sources"])


# =============================================================================
# 6. Self-RAG 결정론적 임계치 & Judge 오류 격리 테스트
# =============================================================================

def test_evaluator_deterministic_thresholds_and_error_isolation(monkeypatch):
    # 결정론적 임계치 경계값 검증
    assert compute_deterministic_pass(faithfulness=0.85, answer_relevance=0.80, total_score=42) is True
    assert compute_deterministic_pass(faithfulness=0.84, answer_relevance=0.95, total_score=55) is False
    assert compute_deterministic_pass(faithfulness=0.95, answer_relevance=0.79, total_score=55) is False
    assert compute_deterministic_pass(faithfulness=0.95, answer_relevance=0.95, total_score=41) is False
    assert THRESHOLDS["faithfulness"] == 0.85

    # 깨진 JSON 응답 시 점수로 뭉개지 않고 judge_error 로 격리
    monkeypatch.setattr(
        llm_adapter,
        "invoke_json",
        lambda **kw: llm_adapter.LLMResult(text="broken", data=None, error="json_parse_error"),
    )
    report, errors = evaluate_answer(
        question="데드락 조건?",
        answer="상호배제, 점유대기, 비선점, 순환대기 [1]",
        sources=[{"n": 1, "title": "Deadlock", "section": "Conditions"}],
        use_llm=True,
    )
    assert report["status"] == "judge_error"
    assert report["total_score"] is None
    assert len(errors) == 1
    assert "json_parse_error" in errors[0]


# =============================================================================
# 7. HITL 2개 지점 (`interrupt()` + `Command(resume=...)`) & Master Graph 통합 테스트
# =============================================================================

@pytest.mark.skipif(not HAS_LANGGRAPH, reason="langgraph 미설치")
def test_hitl_point_1_diagnosis_interrupt_retry_and_confirm():
    """HITL 지점 1: 진단 요약 카드 중단 -> '다시 진단하기' 루프 -> '네, 맞아요' + 기억하기 저장."""
    saved_records: list[dict] = []

    @contextmanager
    def fake_scope():
        yield "fake-db"

    orig_save = ProfileRepository.save_diagnosis
    try:
        ProfileRepository.save_diagnosis = staticmethod(
            lambda db, uid, payload, subject=None: saved_records.append(
                {"uid": uid, "subject": subject, **payload}
            )
        )
        cp = get_checkpointer("memory")
        graph = build_diagnosis_graph(enable_hitl=True, db_factory=fake_scope, checkpointer=cp)
        cfg = {"configurable": {"thread_id": "diag-thread-1"}}

        # 1차 실행: 첨부 이미지 케이스(난이도 3/5) 산출 후 interrupt 중단
        first = graph.invoke(
            {
                "user_id": "u1",
                "subject": "algorithms",
                "intent_choice": 2,
                "experience_choice": 4,
                "tech_domain_choice": 6,
                "self_level_choice": 4,
                "goal_choice": 2,
                "target_role_choice": 4,
                "major_choice": 2,
            },
            config=cfg,
        )
        assert "__interrupt__" in first
        card1 = first["__interrupt__"][0].value
        assert card1["type"] == "diagnosis_confirm"
        assert card1["background"] == "전공자"
        assert card1["difficulty_display"] == "3/5"

        # 2차 재개: '다시 진단하기'(confirmed=False) + 비전공 입문자 선택으로 수정 -> 재중단
        second = graph.invoke(
            Command(
                resume={
                    "confirmed": False,
                    "experience_choice": 1,
                    "tech_domain_choice": 5,
                    "self_level_choice": 1,
                    "major_choice": 3,
                }
            ),
            config=cfg,
        )
        assert "__interrupt__" in second
        card2 = second["__interrupt__"][0].value
        assert card2["background"] == "비전공자"
        assert card2["difficulty"] == 1

        # 3차 재개: '네, 맞아요' + '이 정보 기억하기' -> setup_beginner 완료 & DB 저장
        final = graph.invoke(
            Command(resume={"confirmed": True, "remember_profile": True}),
            config=cfg,
        )
        assert "__interrupt__" not in final
        assert final["level_tier"] == "beginner"
        assert final["retrieval_top_k"] == 4
        assert len(saved_records) == 1
        assert saved_records[0]["uid"] == "u1"
        assert saved_records[0]["remember_profile"] is True
    finally:
        ProfileRepository.save_diagnosis = orig_save


@pytest.mark.skipif(not HAS_LANGGRAPH, reason="langgraph 미설치")
def test_master_graph_multi_subject_parallel_and_hitl_point_2_loop():
    """Master Graph 복수 과목 병렬 실행 + HITL 지점 2(반려 피드백 루프 -> 승인 완료)."""
    @contextmanager
    def fake_scope():
        yield None

    def multi_search(db, query, subject, k=6):
        return {
            "hits": [
                {
                    "id": 10 if subject == "os" else 20,
                    "title": "CPU Scheduling" if subject == "os" else "Priority Queue",
                    "url": f"https://en.wikipedia.org/wiki/{subject}",
                    "section_path": "Overview",
                    "content": (
                        "Operating system scheduling selects runnable processes using ready queues."
                        if subject == "os"
                        else "A priority queue is commonly implemented with a binary heap in O(log n)."
                    ),
                    "sim": 0.68,
                }
            ],
            "max_sim": 0.68,
            "glossary_route": "alias_exact",
            "glossary_terms": [subject],
            "glossary_reason": "",
            "expanded_query": f"{query} {subject}",
            "below_threshold": False,
        }

    # 1) enable_hitl=False (자동/평가 모드): 무중단 완료 + 복수 과목 병렬 통합
    auto_graph = build_tutor_master_graph(
        db_factory=fake_scope,
        search_fn=multi_search,
        use_llm=False,
        enable_hitl=False,
    )
    auto_res = auto_graph.invoke(
        {
            "user_id": "eval-1",
            "subject": "os",
            "level_tier": "intermediate",
            "question": "운영체제 스케줄링과 자료구조 우선순위 큐의 관계는?",
        }
    )
    assert "__interrupt__" not in auto_res
    assert set(auto_res["datasources"]) == {"os", "algorithms"}
    assert set(auto_res["agent_responses"].keys()) == {"os", "algorithms"}
    assert [s["n"] for s in auto_res["sources"]] == [1, 2]
    # 작업지시 ⓶: 비-HITL 기본 설정에서는 평가자가 꺼져 있어야 한다
    assert auto_res.get("evaluation_report") is None

    # 2) 범위 밖 질문 -> llm_fallback 직행 (출처 0건)
    oos_res = auto_graph.invoke(
        {"user_id": "eval-2", "subject": "algorithms", "level_tier": "beginner", "question": "오늘 점심 메뉴 추천해줘"}
    )
    assert oos_res["datasources"] == ["llm_fallback"]
    assert oos_res["sources"] == []

    # 3) enable_hitl=True (대화형 HITL 지점 2): 평가자 강제 ON -> 중단 -> 반려+피드백 재실행 -> 승인 완료
    cp = get_checkpointer("memory")
    hitl_graph = build_tutor_master_graph(
        db_factory=fake_scope,
        search_fn=multi_search,
        use_llm=False,
        enable_hitl=True,
        enable_evaluator=False,  # 명시적으로 False 를 넘겨도 HITL 이 켜지면 강제 ON
        checkpointer=cp,
    )
    cfg = {"configurable": {"thread_id": "chat-hitl-1"}}
    paused = hitl_graph.invoke(
        {
            "user_id": "u-hitl",
            "subject": "os",
            "level_tier": "intermediate",
            "question": "운영체제 스케줄링과 자료구조 우선순위 큐의 관계는?",
        },
        config=cfg,
    )
    assert "__interrupt__" in paused
    review_payload = paused["__interrupt__"][0].value
    assert review_payload["type"] == "answer_review"
    assert review_payload["total_score"] is not None
    assert review_payload["evaluation_report"]["status"] == "ok"

    # 반려 + 사용자 피드백 주입 -> analyze_question 부터 재실행 후 다시 interrupt
    revised = hitl_graph.invoke(
        Command(resume={"decision": "rejected", "feedback": "시간복잡도 비교를 강조해줘"}),
        config=cfg,
    )
    assert "__interrupt__" in revised
    assert revised["iteration_count"] == 1
    assert "시간복잡도 비교를 강조해줘" in revised["final_answer"]

    # 최종 승인 -> approved -> END
    done = hitl_graph.invoke(
        Command(resume={"decision": "approved"}),
        config=cfg,
    )
    assert "__interrupt__" not in done
    assert done["user_decision"] == "approved"


# =============================================================================
# 8. 작업지시 ⓵·⓶·⓷ 최적화 검증 (모킹된 use_llm=True 실호출 경로)
# =============================================================================

@pytest.mark.skipif(not HAS_LANGGRAPH, reason="langgraph 미설치")
@pytest.mark.parametrize(
    "subject,question,glossary_route",
    [
        ("database", "주식 투자 어떻게 시작해?", "abstain"),
        ("network", "넌 누가 만들었어?", "abstain"),
        ("architecture", "환율 지금 얼마야", "abstain"),
        ("os", "what is the weather in seoul", "skip"),
    ],
)
def test_task1_early_oos_reject_skips_crag_and_caps_llm_calls(
    monkeypatch, subject, question, glossary_route
):
    """작업지시 ⓵: 하드코딩 OOS 키워드를 우회한 범위 밖 질문이 CRAG 채점 없이 LLM 1회로 기각된다."""
    @contextmanager
    def fake_scope():
        yield None

    def oos_search(db, query, subj, k=6):
        return {
            "hits": [{"id": 999, "title": "Noise", "url": "u", "section_path": "S", "content": "noise", "sim": 0.16}],
            "max_sim": 0.16,
            "glossary_route": glossary_route,
            "glossary_terms": [],
            "glossary_reason": "below tau",
            "expanded_query": None,
            "below_threshold": True,
        }

    json_calls: list[dict] = []
    text_calls: list[dict] = []

    monkeypatch.setattr(
        llm_adapter,
        "invoke_json",
        lambda **kw: (json_calls.append(kw) or llm_adapter.LLMResult(text="{}", data={})),
    )
    monkeypatch.setattr(
        llm_adapter,
        "invoke_text",
        lambda **kw: (
            text_calls.append(kw)
            or llm_adapter.LLMResult(
                text="자료에서 확인되지 않으며 CS 과목 범위 밖 질문입니다. 현재 과목 주제로 도와드릴게요."
            )
        ),
    )

    # 기본(평가자 OFF) 과 평가자 ON 양쪽 모두 OOS 는 LLM 1회로 끝나야 한다
    for eval_flag in (False, True):
        json_calls.clear()
        text_calls.clear()
        graph = build_tutor_master_graph(
            db_factory=fake_scope,
            search_fn=oos_search,
            use_llm=True,
            enable_hitl=False,
            enable_evaluator=eval_flag,
            enable_web_search=False,
        )
        res = graph.invoke(
            {
                "user_id": "eval-oos",
                "subject": subject,
                "level_tier": "intermediate",
                "question": question,
            }
        )
        assert len(json_calls) == 0, f"CRAG 채점/정제/평가가 호출되면 안 됨: {len(json_calls)}"
        assert len(text_calls) == 1, f"OOS 폴백 1회만 호출되어야 함: {len(text_calls)}"
        assert res["sources"] == []
        assert res["is_out_of_scope"] is True
        assert res["low_similarity_notice"] is not None
        assert res["agent_responses"][subject]["early_rejected"] is True


@pytest.mark.skipif(not HAS_LANGGRAPH, reason="langgraph 미설치")
def test_task2_and_task3_single_subject_one_gen_with_personalization_and_tier_tokens(monkeypatch):
    """작업지시 ⓶·⓷: 비-HITL 평가자 OFF + 단일 과목 생성 1회 통합(레벨별 문체·티어별 토큰 상한 유지)."""
    assert settings.langgraph_enable_evaluator is False

    tier_store = {"u-free": SimpleNamespace(tier="free", profile_meta={}),
                  "u-paid": SimpleNamespace(tier="paid", profile_meta={})}

    class FakeTierDB:
        def get(self, model, pk):
            return tier_store.get(pk)

    @contextmanager
    def fake_scope():
        yield FakeTierDB()

    def cs_search(db, query, subj, k=6):
        return {
            "hits": [
                {
                    "id": 1 if subj == "algorithms" else 2,
                    "title": "Quicksort" if subj == "algorithms" else "CPU Scheduling",
                    "url": f"https://en.wikipedia.org/wiki/{subj}",
                    "section_path": "Complexity",
                    "content": "Quicksort has worst-case O(n^2) time complexity when pivot is unbalanced.",
                    "sim": 0.72,
                }
            ],
            "max_sim": 0.72,
            "glossary_route": "alias_exact",
            "glossary_terms": ["Quicksort"],
            "glossary_reason": "",
            "expanded_query": f"{query} Quicksort",
            "below_threshold": False,
        }

    json_calls: list[dict] = []
    text_calls: list[dict] = []

    def fake_invoke_json(**kw):
        json_calls.append(kw)
        return llm_adapter.LLMResult(
            text='{"grade":"correct","relevance_score":0.95,"reason":"direct match"}',
            data={"grade": "correct", "relevance_score": 0.95, "reason": "direct match"},
        )

    def fake_invoke_text(**kw):
        text_calls.append(kw)
        sys_text = kw.get("system", "")
        style = (
            "입문" if "입문·기초 트랙" in sys_text
            else "심화" if "심화·설계 트랙" in sys_text
            else "중급" if "체계·응용 트랙" in sys_text
            else "과목요약"
        )
        return llm_adapter.LLMResult(text=f"[{style}] 퀵정렬 최악 시간복잡도는 O(n^2)입니다 [1].")

    monkeypatch.setattr(llm_adapter, "invoke_json", fake_invoke_json)
    monkeypatch.setattr(llm_adapter, "invoke_text", fake_invoke_text)

    graph = build_tutor_master_graph(
        db_factory=fake_scope,
        search_fn=cs_search,
        use_llm=True,
        enable_hitl=False,
    )

    # 1) 단일 과목 × 3개 레벨 × free/paid 티어 검증
    level_expectations = [
        ("u-free", "beginner", "입문·기초 트랙", settings.free_max_tokens, "[입문]"),
        ("u-paid", "intermediate", "체계·응용 트랙", settings.paid_max_tokens, "[중급]"),
        ("u-paid", "advanced", "심화·설계 트랙", settings.paid_max_tokens, "[심화]"),
    ]
    answers_by_level: dict[str, str] = {}
    for uid, level, expected_prompt_marker, expected_tokens, expected_tag in level_expectations:
        json_calls.clear()
        text_calls.clear()
        res = graph.invoke(
            {
                "user_id": uid,
                "subject": "algorithms",
                "level_tier": level,
                "question": "퀵정렬의 최악 시간복잡도와 그 이유는?",
            }
        )
        # 채점 1회(hit 1개) + 생성 1회(synthesize 생략) + 라우터 0회("와 그" 오발동 방지) + 평가자 0회
        assert len(json_calls) == 1
        assert len(text_calls) == 1
        assert expected_prompt_marker in text_calls[0]["system"]
        assert text_calls[0]["max_tokens"] == expected_tokens
        assert res["final_answer"].startswith(expected_tag)
        assert res.get("evaluation_report") is None
        answers_by_level[level] = res["final_answer"]

    # 3개 레벨별 문체가 실제로 다르게 생성되는지 확인
    assert len(set(answers_by_level.values())) == 3

    # 2) 다중 과목 비교 질문은 기존 통합 경로(과목별 초안 2회 + 최종 통합 1회 = 생성 3회)를 유지
    json_calls.clear()
    text_calls.clear()
    multi_res = graph.invoke(
        {
            "user_id": "u-paid",
            "subject": "os",
            "level_tier": "intermediate",
            "question": "운영체제 스케줄링과 자료구조 우선순위 큐의 관계는?",
        }
    )
    assert set(multi_res["datasources"]) == {"os", "algorithms"}
    assert len(text_calls) == 3
    # 마지막 호출이 개인화 통합 생성(paid_max_tokens=1500)
    assert "체계·응용 트랙" in text_calls[-1]["system"]
    assert "복수 과목 통합" in text_calls[-1]["system"]
    assert text_calls[-1]["max_tokens"] == settings.paid_max_tokens


@pytest.mark.skipif(not HAS_LANGGRAPH, reason="langgraph 미설치")
def test_short_term_memory_persists_loads_and_contextualizes_followup(monkeypatch):
    """사용자별 단기 대화 메모리: Turn 1 저장 -> Turn 2 자동 로드 + 후속 지시어 검색 보강 + history 주입."""
    from db.repositories import ChatHistoryRepository

    stored_turns: dict[tuple[str, str], list[dict]] = {}

    @contextmanager
    def fake_scope():
        yield "fake-db"

    def fake_recent(db, user_id, subject, limit=6):
        return list(stored_turns.get((user_id, subject), []))[-limit:]

    def fake_save(db, user_id, subject, question, answer, sources=None):
        bucket = stored_turns.setdefault((user_id, subject), [])
        bucket.append({"role": "user", "content": question, "sources": []})
        bucket.append({"role": "assistant", "content": answer, "sources": sources or []})

    monkeypatch.setattr(ChatHistoryRepository, "recent_turns", staticmethod(fake_recent))
    monkeypatch.setattr(ChatHistoryRepository, "save_turn", staticmethod(fake_save))

    seen_queries: list[str] = []

    def tracking_search(db, query, subj, k=6):
        seen_queries.append(query)
        return {
            "hits": [
                {
                    "id": 10,
                    "title": "Quicksort",
                    "url": "https://en.wikipedia.org/wiki/Quicksort",
                    "section_path": "Pivot",
                    "content": "Median-of-three pivot selection avoids worst-case O(n^2) on sorted arrays.",
                    "sim": 0.68,
                }
            ],
            "max_sim": 0.68,
            "glossary_route": "alias_exact",
            "glossary_terms": ["Quicksort"],
            "glossary_reason": "",
            "expanded_query": f"{query} Quicksort",
            "below_threshold": False,
        }

    text_calls: list[dict] = []
    monkeypatch.setattr(
        llm_adapter,
        "invoke_json",
        lambda **kw: llm_adapter.LLMResult(
            text='{"grade":"correct","relevance_score":0.95,"reason":"ok"}',
            data={"grade": "correct", "relevance_score": 0.95, "reason": "ok"},
        ),
    )
    monkeypatch.setattr(
        llm_adapter,
        "invoke_text",
        lambda **kw: (
            text_calls.append(kw)
            or llm_adapter.LLMResult(text=f"답변(history={len(kw.get('history') or [])}): 피벗 선택 설명 [1].")
        ),
    )

    graph = build_tutor_master_graph(
        db_factory=fake_scope,
        search_fn=tracking_search,
        use_llm=True,
        enable_hitl=False,
        persist_history=True,
    )

    # Turn 1: 신규 사용자 -> history 0건, 응답 후 chat_turns 저장
    res1 = graph.invoke(
        {
            "user_id": "u-mem",
            "subject": "algorithms",
            "level_tier": "intermediate",
            "user_tier": "paid",
            "question": "퀵정렬의 최악 시간복잡도는?",
        }
    )
    assert res1["saved_to_history"] is True
    assert text_calls[-1]["history"] == []
    assert seen_queries[-1] == "퀵정렬의 최악 시간복잡도는?"

    # Turn 2: 같은 사용자의 후속 지시어 질문 -> Turn 1(2메시지) 자동 로드 + 검색 쿼리에 직전 주제 보강
    res2 = graph.invoke(
        {
            "user_id": "u-mem",
            "subject": "algorithms",
            "level_tier": "intermediate",
            "user_tier": "paid",
            "question": "방금 말한 피벗 고르는 예시 좀 더 들어줘",
        }
    )
    assert len(res2["chat_history"]) == 2
    assert len(text_calls[-1]["history"]) == 2
    assert "퀵정렬의 최악 시간복잡도는?" in seen_queries[-1]
    assert "방금 말한 피벗" in seen_queries[-1]

    # 다른 사용자(u-other)는 격리되어 history 0건
    res_other = graph.invoke(
        {
            "user_id": "u-other",
            "subject": "algorithms",
            "level_tier": "intermediate",
            "user_tier": "paid",
            "question": "퀵정렬이란?",
        }
    )
    assert res_other["chat_history"] == []
    assert text_calls[-1]["history"] == []


# =============================================================================
# 9. X-Ray Mermaid 시각화 & FastAPI 라우터 연동 검증
# =============================================================================

@pytest.mark.skipif(not HAS_LANGGRAPH, reason="langgraph 미설치")
def test_master_graph_xray_mermaid_and_router_registration():
    # 기본 비-HITL 그래프는 early_oos_reject 를 포함하고 evaluate_answer/human_review 없이 경량 구성
    lean_graph = build_tutor_master_graph(use_llm=False, enable_hitl=False)
    lean_mermaid = lean_graph.get_graph(xray=True).draw_mermaid()
    assert "early_oos_reject" in lean_mermaid
    assert "evaluate_answer" not in lean_mermaid
    assert "human_review" not in lean_mermaid

    # HITL 활성 전체 그래프는 evaluate_answer + human_review + 6과목 서브그래프를 모두 포함
    full_graph = build_tutor_master_graph(use_llm=False, enable_hitl=True)
    mermaid = full_graph.get_graph(xray=True).draw_mermaid()
    for node_name in (
        "analyze_question",
        "search_algorithms",
        "search_os",
        "search_database",
        "search_network",
        "search_architecture",
        "search_software",
        "early_oos_reject",
        "synthesize_final_answer",
        "evaluate_answer",
        "human_review",
    ):
        assert node_name in mermaid

    from routers.agent import inspect_graph, router

    paths = {r.path for r in router.routes}
    assert "/agent/diagnose" in paths
    assert "/agent/diagnose/confirm" in paths
    assert "/agent/chat" in paths
    assert "/agent/chat/resume" in paths
    assert "/agent/graph" in paths
    assert "analyze_question" in inspect_graph(xray=False)["mermaid"]
