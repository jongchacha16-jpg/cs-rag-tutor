"""LangGraph 7단계 진단 + 수준별 조건부 엣지 + RAG 검증 분기 단위 테스트."""
from services.tutor import langgraph_tutor as lg


def _run_diagnosis_pipeline(initial: dict) -> dict:
    """langgraph 미설치 환경에서도 노드 1~9 + 조건부 엣지 1 + 수준별 설정 노드를 순차 실행."""
    state = dict(initial)
    for fn in (
        lg.node_parse_intent,
        lg.node_parse_experience,
        lg.node_parse_tech_domain,
        lg.node_parse_self_level,
        lg.node_parse_goal,
        lg.node_parse_target_role,
        lg.node_parse_major,
        lg.node_synthesize_profile,
        lg.node_confirm_profile,
    ):
        state.update(fn(state))
    return state


def test_intent_options_has_5_items():
    assert len(lg.INTENT_OPTIONS) == 5
    assert "기본기" in lg.INTENT_OPTIONS[1]
    assert "취업" in lg.INTENT_OPTIONS[2]
    assert "면접" in lg.INTENT_OPTIONS[3]


def test_uploaded_screenshot_persona_routes_to_intermediate_3_of_5():
    """첨부 이미지('혼터디 AI') 케이스: 전공자(데이터·AI·통계), 난이도 3/5, 취업·이직 준비, 약한 영역 -."""
    state = _run_diagnosis_pipeline({
        "subject": "algorithms",
        "question": "퀵정렬과 병합정렬의 차이는?",
        "intent_choice": 2,
        "experience_choice": 4,
        "tech_domain_choice": 6,
        "self_level_choice": 4,
        "goal_choice": 2,
        "target_role_choice": 4,
        "major_choice": 2,
        "profile_confirmed": True,
    })

    assert state["background"] == "전공자"
    assert state["difficulty"] == 3
    assert state["level_tier"] == "intermediate"
    assert state["purpose"] == "취업·이직 준비"
    assert state["weak_areas"] == []

    route = lg.route_after_confirm(state)
    assert route == "intermediate"

    state.update(lg.node_setup_intermediate(state))
    assert state["retrieval_top_k"] == 6
    assert state["retrieval_strategy"] == "balanced_application"
    assert "난이도: 3/5 (intermediate)" in state["system_message"]
    assert "취업·이직 준비" in state["system_message"]
    assert "특정 취약 영역 없음" in state["system_message"]


def test_beginner_persona_routes_to_beginner_with_weak_areas():
    """비전공 입문자 + 백엔드 지망 -> 난이도 1/5, beginner 분기, top_k=4, 약한 영역 추론."""
    state = _run_diagnosis_pipeline({
        "subject": "os",
        "question": "프로세스와 스레드의 차이가 뭔가요?",
        "intent_choice": 1,
        "experience_choice": 1,
        "tech_domain_choice": 5,
        "self_level_choice": 1,
        "goal_choice": 4,
        "target_role_choice": 1,
        "major_choice": 3,
        "profile_confirmed": True,
    })

    assert state["background"] == "비전공자"
    assert state["difficulty"] == 1
    assert state["level_tier"] == "beginner"
    assert state["purpose"] == "CS 기초 입문"
    assert state["weak_areas"] == ["algorithms", "os", "database"]
    assert lg.route_after_confirm(state) == "beginner"

    state.update(lg.node_setup_beginner(state))
    assert state["retrieval_top_k"] == 4
    assert state["retrieval_strategy"] == "basic_definition"
    assert "입문·기초 트랙" in state["system_message"]
    assert "운영체제(os)" in state["system_message"]


def test_advanced_persona_routes_to_advanced_and_interview_directive():
    """컴공 전공 + 실무/DB·서버 경험 + 수준 4 + 면접 목표 -> 난이도 5/5, advanced 분기, top_k=8."""
    state = _run_diagnosis_pipeline({
        "subject": "database",
        "question": "MVCC와 2PL의 동시성 제어 트레이드오프를 비교해줘",
        "intent_choice": 3,
        "experience_choice": 4,
        "tech_domain_choice": 2,
        "self_level_choice": 4,
        "goal_choice": 3,
        "target_role_choice": 1,
        "major_choice": 1,
        "profile_confirmed": True,
    })

    assert state["background"] == "전공자"
    assert state["difficulty"] == 5
    assert state["level_tier"] == "advanced"
    assert state["purpose"] == "기술 면접 집중 대비"
    assert state["weak_areas"] == ["algorithms"]
    assert lg.route_after_confirm(state) == "advanced"

    state.update(lg.node_setup_advanced(state))
    assert state["retrieval_top_k"] == 8
    assert state["retrieval_strategy"] == "deep_tradeoff"
    assert "심화·설계 트랙" in state["system_message"]
    assert "면접관에게 30초 안에 말할 핵심 답변" in state["system_message"]


def test_retry_diagnosis_conditional_edge():
    """'다시 진단하기'(profile_confirmed=False) 선택 시 retry_diagnosis 분기."""
    state = _run_diagnosis_pipeline({
        "intent_choice": 1,
        "experience_choice": 2,
        "tech_domain_choice": 1,
        "self_level_choice": 2,
        "goal_choice": 4,
        "target_role_choice": 1,
        "major_choice": 4,
        "profile_confirmed": False,
    })
    assert lg.route_after_confirm(state) == "retry_diagnosis"


def test_retrieval_quality_conditional_edges():
    """조건부 엣지 2: 유사도 충족 -> generate / 미달 1차 -> rewrite_query / 재시도 후 미달 -> fallback_notice."""
    assert lg.route_retrieval_quality({
        "question": "데드락 조건",
        "retrieved_hits": [{"id": 1, "sim": 0.42}],
        "max_sim": 0.42,
        "rewrite_attempts": 0,
    }) == "generate"

    assert lg.route_retrieval_quality({
        "question": "나중에 들어온 것이 먼저 나가는 자료구조",
        "retrieved_hits": [{"id": 1, "sim": 0.18}],
        "max_sim": 0.18,
        "rewrite_attempts": 0,
    }) == "rewrite_query"

    assert lg.route_retrieval_quality({
        "question": "점심 메뉴 추천해줘",
        "retrieved_hits": [{"id": 1, "sim": 0.19}],
        "max_sim": 0.19,
        "rewrite_attempts": 1,
    }) == "fallback_notice"
