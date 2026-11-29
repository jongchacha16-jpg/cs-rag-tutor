"""LLM 호출 어댑터 및 공용 JSON 추출 파서 (안 A: 기존 core/llm.py 재사용).

설계 원칙:
1. 기존 `core/llm.py` (`httpx` 기반 OpenAI 호환 클라이언트 + 검증된 Langfuse v5
   토큰/캐시/비용 자동 계측)을 단일 통로로 재사용한다.
2. `core.llm.client.messages.create` 는 매 호출마다 독립 `httpx.Client` 를 열고 닫으므로
   LangGraph 의 병렬 `Send` 워커와 복수 과목 서브에이전트에서 Thread-Safe 하다.
3. JSON 파싱 실패나 네트워크/API 오류를 조용히 점수나 빈 값으로 뭉개지 않고
   `LLMResult.error` 로 명시 반환하여 호출자(CRAG / Evaluator)가 안전하게 격리할 수 있다.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from core.config import settings

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


@dataclass
class LLMResult:
    """어댑터 호출 결과 (텍스트·파싱된 JSON·오류 정보 포함)."""

    text: str = ""
    data: dict[str, Any] | None = None
    error: str | None = None
    model: str = ""
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None


def parse_json_response(raw_text: str) -> dict[str, Any] | None:
    """LLM 응답 문자열에서 JSON 객체를 견고하게 추출한다.

    처리 순서:
    1. 원문 전체를 JSON 으로 직접 파싱
    2. ```json ... ``` 코드 펜스 내부 추출
    3. 문자열 내 첫 번째 '{' ~ 마지막 '}' 구간 추출
    """
    if not raw_text:
        return None
    stripped = raw_text.strip()

    # 1) 순수 JSON 직접 파싱
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2) 코드 펜스 내부 추출
    m = _JSON_FENCE_RE.search(stripped)
    if m:
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # 3) 최외곽 중괄호 구간 추출
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(stripped[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


def _extract_usage(resp: Any) -> dict[str, int]:
    u = getattr(resp, "usage", None)
    if not u:
        return {}
    return {
        "input_tokens": int(getattr(u, "input_tokens", 0) or 0),
        "cache_read_input_tokens": int(getattr(u, "cache_read_input_tokens", 0) or 0),
        "output_tokens": int(getattr(u, "output_tokens", 0) or 0),
    }


def invoke_text(
    *,
    system: str,
    user_content: str,
    history: list[dict[str, str]] | None = None,
    max_tokens: int | None = None,
    model: str | None = None,
    fallback: str = "",
) -> LLMResult:
    """기존 `core.llm.client.messages.create` 로 텍스트 응답을 생성한다.

    `history` 가 전달되면 classic `chain.py` 와 동일하게 최근 `(user, assistant)` 턴을
    `messages` 앞단에 붙여 멀티턴 단기 대화 문맥을 유지한다.
    """
    target_model = model or settings.llm_model
    tokens = max_tokens or settings.paid_max_tokens
    messages: list[dict[str, str]] = []
    for turn in history or ():
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_content})

    try:
        from core.llm import cached_system, client

        resp = client.messages.create(
            model=target_model,
            system=cached_system(system),
            messages=messages,
            max_tokens=tokens,
        )
        text = resp.content[0].text if getattr(resp, "content", None) else ""
        return LLMResult(
            text=text,
            model=target_model,
            usage=_extract_usage(resp),
        )
    except Exception as exc:  # pragma: no cover — 외부 API 장애 격리
        logger.warning("LLM 텍스트 호출 실패 (%s): %s", target_model, exc)
        return LLMResult(
            text=fallback,
            error=f"{type(exc).__name__}: {exc}",
            model=target_model,
        )


def invoke_json(
    *,
    system: str,
    user_content: str,
    max_tokens: int = 512,
    default: dict[str, Any] | None = None,
    model: str | None = None,
) -> LLMResult:
    """LLM 에게 JSON 객체 응답을 요청하고 안전하게 파싱한다.

    파싱에 실패하면 `data` 에 `default` 복사본을 채우되, `error` 에 실패 원인을
    명시해 호출자(예: Evaluator 의 `judge_error` 격리)가 정상 응답과 구분할 수 있게 한다.
    """
    res = invoke_text(
        system=system,
        user_content=user_content,
        max_tokens=max_tokens,
        model=model,
        fallback="",
    )
    if not res.ok:
        res.data = dict(default) if default is not None else None
        return res

    parsed = parse_json_response(res.text)
    if parsed is None:
        res.data = dict(default) if default is not None else None
        res.error = "json_parse_error: 응답에서 유효한 JSON 객체를 추출하지 못했습니다."
        return res

    res.data = parsed
    return res
