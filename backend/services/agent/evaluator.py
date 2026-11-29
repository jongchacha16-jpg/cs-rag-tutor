"""Self-RAG 결정론적 품질 게이트 + LAR_04 6축 60점 답변 평가 모듈.

설계 원칙 (`docs/langgraph/LangGraph_Self_RAG_설계.md` + `LAR_04_LangGraph_Legal_Agent.ipynb`):
1. **결정론적 코드 임계치(`THRESHOLDS`)**: LLM 의 자의적 PASS/FAIL 선언을 믿지 않고
   `faithfulness >= 0.85`, `answer_relevance >= 0.80`, `total_score >= 42/60` 으로
   코드가 직접 통과 여부를 판정한다.
2. **평가기 오류 격리(`judge_error`)**: JSON 파싱 실패나 Judge API 장애 시 가짜 0점/1점을
   만들지 않고 `status="judge_error"` 로 격리 기록한다.
3. **일반 지식 명시 문장 보호**: 답변에 "자료에서 확인되지 않음" / "일반 지식" 단서가 붙은
   안내 문장은 환각으로 오탐하지 않도록 프롬프트와 휴리스틱 모두에서 보호한다.
"""
from __future__ import annotations

import re
from typing import Any

from core import observability as obs
from core.config import settings
from services.agent import llm_adapter
from services.agent.prompts import EVALUATOR_SYSTEM
from services.agent.state import TutorAgentState

THRESHOLDS: dict[str, float] = {
    "faithfulness": 0.85,
    "answer_relevance": 0.80,
    "min_total_score": 42,
}

SIX_AXES: tuple[str, ...] = (
    "accuracy",
    "relevance",
    "completeness",
    "citation_accuracy",
    "clarity_conciseness",
    "objectivity",
)

_CITATION_RE = re.compile(r"\[\d+\]")


def compute_deterministic_pass(
    *,
    faithfulness: float,
    answer_relevance: float,
    total_score: int,
) -> bool:
    """`THRESHOLDS` 기준에 따라 결정론적으로 품질 통과 여부를 판정한다."""
    return (
        faithfulness >= THRESHOLDS["faithfulness"]
        and answer_relevance >= THRESHOLDS["answer_relevance"]
        and total_score >= THRESHOLDS["min_total_score"]
    )


def _clamp_int(val: Any, lo: int = 0, hi: int = 10) -> int | None:
    try:
        return max(lo, min(hi, int(round(float(val)))))
    except (TypeError, ValueError):
        return None


def _clamp_float(val: Any, lo: float = 0.0, hi: float = 1.0) -> float | None:
    try:
        return round(max(lo, min(hi, float(val))), 4)
    except (TypeError, ValueError):
        return None


def _heuristic_evaluate(
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """`use_llm=False` (오프라인 단위 테스트·드라이런) 전용 결정론적 평가기."""
    has_answer = bool((answer or "").strip())
    has_citations = bool(_CITATION_RE.search(answer or ""))
    has_disclaimer = "확인되지 않음" in (answer or "") or "일반 지식" in (answer or "")

    if not has_answer:
        scores = {axis: 2 for axis in SIX_AXES}
        faith, rel = 0.2, 0.2
        brief = "생성된 답변이 비어 있어 재생성이 필요합니다."
        suggestions = ["검색 근거를 바탕으로 핵심 개념 답변을 작성하세요."]
    else:
        cite_score = 9 if (has_citations or not sources or has_disclaimer) else 6
        scores = {
            "accuracy": 8,
            "relevance": 9 if question else 8,
            "completeness": 8,
            "citation_accuracy": cite_score,
            "clarity_conciseness": 8,
            "objectivity": 9 if (has_citations or has_disclaimer) else 7,
        }
        faith = 0.92 if (has_citations or has_disclaimer or not sources) else 0.78
        rel = 0.90 if len(answer.strip()) >= 15 else 0.70
        brief = "근거 인용과 구조가 기준을 충족합니다." if faith >= 0.85 else "출처 인용 보강이 필요합니다."
        suggestions = [] if faith >= 0.85 else ["답변 문장 끝에 [1], [2] 형식의 출처 번호를 보강하세요."]

    total_score = sum(scores.values())
    passed = compute_deterministic_pass(
        faithfulness=faith,
        answer_relevance=rel,
        total_score=total_score,
    )
    return {
        "status": "ok",
        "scores": scores,
        "total_score": total_score,
        "max_score": 60,
        "faithfulness": faith,
        "answer_relevance": rel,
        "passed": passed,
        "thresholds": dict(THRESHOLDS),
        "unsupported_claims": [],
        "brief_evaluation": brief,
        "improvement_suggestions": suggestions,
    }


def evaluate_answer(
    *,
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
    agent_responses: dict[str, dict[str, Any]] | None = None,
    user_feedback: str = "",
    use_llm: bool = True,
    model: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """답변을 6축(60점) + Self-RAG 지표로 평가하고 `(report, judge_errors)` 를 반환한다."""
    with obs.observe(
        "agent.evaluate_answer",
        as_type="evaluator",
        input={"question": question, "sources_count": len(sources)},
    ) as span:
        if not use_llm:
            report = _heuristic_evaluate(question, answer, sources)
            obs.safe_update(
                span,
                output={"total_score": report["total_score"], "passed": report["passed"]},
                metadata={"status": "ok", "mode": "heuristic"},
            )
            return report, []

        # 근거 요약 문자열 구성
        evidence_lines: list[str] = []
        for s in sources[:12]:
            evidence_lines.append(
                f"[{s.get('n', '?')}] ({s.get('subject', '-')}/{s.get('origin', 'corpus')}) "
                f"{s.get('title', '')} > {s.get('section', '')}"
            )
        if agent_responses:
            for subj, resp in agent_responses.items():
                for st in (resp.get("knowledge_strips") or [])[:4]:
                    evidence_lines.append(
                        f"- ({subj}) {st.get('source', '')}: {(st.get('content') or '')[:240]}"
                    )

        judge_model = model or settings.judge_model or settings.llm_model
        user_prompt = (
            f"[사용자 질문]\n{question}\n\n"
            f"[이전 사용자 피드백]\n{user_feedback or '없음'}\n\n"
            f"[참고 근거 목록]\n{chr(10).join(evidence_lines) or '없음'}\n\n"
            f"[생성된 답변]\n{answer}"
        )

        res = llm_adapter.invoke_json(
            system=EVALUATOR_SYSTEM,
            user_content=user_prompt,
            max_tokens=512,
            default=None,
            model=judge_model,
        )

        # 오류 격리: LLM 장애나 깨진 JSON 을 임의 점수로 뭉개지 않는다
        if not res.ok or not isinstance(res.data, dict):
            err = res.error or "judge_error: 평가 JSON 응답이 비어 있습니다."
            report = {
                "status": "judge_error",
                "scores": {},
                "total_score": None,
                "max_score": 60,
                "faithfulness": None,
                "answer_relevance": None,
                "passed": True,  # fail-open: 평가기 장애로 사용자 응답을 무한 루프에 가두지 않음
                "thresholds": dict(THRESHOLDS),
                "unsupported_claims": [],
                "brief_evaluation": f"평가기 오류로 자동 채점을 생략했습니다 ({err}).",
                "improvement_suggestions": [],
                "error": err,
            }
            obs.safe_update(span, level="WARNING", status_message=err, output=report)
            return report, [err]

        raw_scores = res.data.get("scores")
        parsed_scores: dict[str, int] = {}
        invalid_fields: list[str] = []
        if isinstance(raw_scores, dict):
            for axis in SIX_AXES:
                v = _clamp_int(raw_scores.get(axis))
                if v is None:
                    invalid_fields.append(f"scores.{axis}")
                else:
                    parsed_scores[axis] = v
        else:
            invalid_fields.append("scores")

        faith = _clamp_float(res.data.get("faithfulness"))
        rel = _clamp_float(res.data.get("answer_relevance"))
        if faith is None:
            invalid_fields.append("faithfulness")
        if rel is None:
            invalid_fields.append("answer_relevance")

        if invalid_fields:
            err = f"judge_schema_error: 누락/비정상 필드 {invalid_fields}"
            report = {
                "status": "judge_error",
                "scores": parsed_scores,
                "total_score": None,
                "max_score": 60,
                "faithfulness": faith,
                "answer_relevance": rel,
                "passed": True,
                "thresholds": dict(THRESHOLDS),
                "unsupported_claims": [],
                "brief_evaluation": f"평가기 스키마 오류로 자동 채점을 격리했습니다 ({err}).",
                "improvement_suggestions": [],
                "error": err,
            }
            obs.safe_update(span, level="WARNING", status_message=err, output=report)
            return report, [err]

        total_score = sum(parsed_scores.values())
        assert faith is not None and rel is not None
        passed = compute_deterministic_pass(
            faithfulness=faith,
            answer_relevance=rel,
            total_score=total_score,
        )
        report = {
            "status": "ok",
            "scores": parsed_scores,
            "total_score": total_score,
            "max_score": 60,
            "faithfulness": faith,
            "answer_relevance": rel,
            "passed": passed,
            "thresholds": dict(THRESHOLDS),
            "unsupported_claims": list(res.data.get("unsupported_claims") or []),
            "brief_evaluation": str(res.data.get("brief_evaluation", "")),
            "improvement_suggestions": list(res.data.get("improvement_suggestions") or []),
        }
        obs.safe_update(
            span,
            output={
                "total_score": total_score,
                "faithfulness": faith,
                "answer_relevance": rel,
                "passed": passed,
            },
            metadata={"status": "ok", "judge_model": judge_model},
        )
        return report, []


def make_evaluate_node(*, use_llm: bool = True, model: str | None = None):
    """Master Graph 용 `evaluate_answer` 노드를 생성한다."""

    def evaluate_answer_node(state: TutorAgentState) -> dict[str, Any]:
        report, errors = evaluate_answer(
            question=state.get("question", ""),
            answer=state.get("final_answer", ""),
            sources=state.get("sources") or [],
            agent_responses=state.get("agent_responses"),
            user_feedback=state.get("user_feedback", ""),
            use_llm=use_llm,
            model=model,
        )
        prev_errors = list(state.get("judge_errors") or [])
        eval_retry = state.get("eval_retry_count", 0)
        passed = bool(report.get("passed", True))
        return {
            "evaluation_report": report,
            "eval_passed": passed,
            "eval_retry_count": eval_retry if passed else eval_retry + 1,
            "judge_errors": [*prev_errors, *errors],
        }

    return evaluate_answer_node
