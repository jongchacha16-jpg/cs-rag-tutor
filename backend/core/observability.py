"""Langfuse 관측 — 키가 없으면 전체가 no-op 이 된다 (제약 C3).

`core/llm.py` 가 이 프로젝트 모든 LLM 호출의 단일 통로이므로 계측을 거기에만 둔다.
호출부(chain.py, diagnose.py, curriculum.py)는 변경하지 않는다 (제약 C1).

설계 원칙 두 가지:
  1. 관측은 절대 앱을 깨뜨리지 않는다. 초기화·스팬 생성 실패는 경고만 남기고 계속 간다.
  2. 호출부가 `if langfuse:` 로 분기하지 않는다. 꺼져 있으면 NULL_SPAN 이 조용히 받는다.
"""
import contextlib
import logging
import threading
from typing import Any

from core.config import settings

logger = logging.getLogger(__name__)

_client = None
_initialized = False
# 동기 경로는 FastAPI 스레드풀에서 돌아 첫 요청들이 동시에 들어올 수 있다.
# 래치를 먼저 세우면 생성 중인 클라이언트를 None 으로 보고 트레이스를 흘린다.
_init_lock = threading.Lock()


def client():
    """Langfuse 클라이언트 또는 None. 최초 호출에서 한 번만 초기화한다."""
    global _client, _initialized
    if _initialized:
        return _client
    with _init_lock:
        if _initialized:            # 락 대기 중 다른 스레드가 끝냈을 수 있다
            return _client
        _client = _build_client()
        _initialized = True         # 생성이 끝난 뒤에 래치를 세운다
        return _client


def _build_client():
    pk, sk, url = (settings.langfuse_public_key,
                   settings.langfuse_secret_key,
                   settings.langfuse_base_url)
    if not (pk and sk):
        return None  # 계측 비활성 — 정상 경로다 (C3)
    if not url:
        logger.warning(
            "Langfuse 키가 설정됐으나 LANGFUSE_BASE_URL 이 비어 있어 계측을 끕니다. "
            "키는 리전에 묶여 있으므로 호스트를 함께 지정해야 합니다.")
        return None
    try:
        from langfuse import Langfuse
        return Langfuse(public_key=pk, secret_key=sk, base_url=url)
    except Exception as e:  # 패키지 부재·인증 설정 오류 등
        logger.warning("Langfuse 초기화 실패 — 계측 없이 계속합니다: %s", e)
        return None


class _NullSpan:
    """계측이 꺼져 있을 때의 빈 스팬. 호출부에 분기를 만들지 않기 위해 존재한다."""

    def update(self, **_: Any) -> "_NullSpan":
        return self

    def end(self, **_: Any) -> "_NullSpan":
        return self


NULL_SPAN = _NullSpan()


def start_observation(name: str, as_type: str = "span", **kw):
    """스팬을 열고 객체를 돌려준다. 끝낼 책임은 호출자에게 있다(`.end()`).

    컨텍스트 매니저를 쓰지 않는 이유: 스트리밍은 `__aenter__` 에서 열고
    `__aexit__` 에서 닫아야 해서 `with` 블록 하나에 담기지 않는다.
    """
    c = client()
    if c is None:
        return NULL_SPAN
    try:
        return c.start_observation(name=name, as_type=as_type, **kw)
    except Exception as e:
        logger.warning("Langfuse 스팬 생성 실패 — 계측 없이 계속합니다: %s", e)
        return NULL_SPAN


@contextlib.contextmanager
def observe(name: str, as_type: str = "span", **kw):
    """스팬을 **현재 스팬으로** 열고 블록이 끝나면 닫는다.

    `start_observation` 과의 차이: 이쪽은 활성 컨텍스트에 자신을 올린다. 그래서 블록
    안에서 만들어지는 스팬이 **자식으로 중첩**된다 (예: `hybrid.search` 안의 `embed`).
    스팬을 열지 못하면 `NULL_SPAN` 을 내주고 본문은 그대로 실행한다 (C3).

    본문 예외는 그대로 올리되(스팬에 ERROR 를 남기고), 스팬 기계장치 자체의 실패는
    삼킨다 — 관측이 앱을 깨뜨리지 않는다.
    """
    c = client()
    cm, span = None, NULL_SPAN
    if c is not None:
        try:
            cm = c.start_as_current_observation(name=name, as_type=as_type, **kw)
            span = cm.__enter__()
        except Exception as e:
            logger.warning("Langfuse 스팬 시작 실패 — 계측 없이 계속합니다: %s", e)
            cm, span = None, NULL_SPAN
    try:
        yield span
    except BaseException as e:
        safe_update(span, level="ERROR", status_message=f"{type(e).__name__}: {e}")
        raise
    finally:
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception as e:
                logger.warning("Langfuse 스팬 종료 실패 — 무시합니다: %s", e)


@contextlib.contextmanager
def trace_attributes(**kw):
    """`user_id`/`session_id`/`tags` 등을 트레이스 전체에 전파한다. 실패해도 무해하다."""
    c = client()
    if c is None or not kw:
        yield
        return
    try:
        from langfuse import propagate_attributes
        with propagate_attributes(**kw):
            yield
    except Exception as e:
        logger.warning("Langfuse 속성 전파 실패 — 무시합니다: %s", e)
        yield


def safe_update(span, **kw) -> None:
    """스팬 속성 갱신. 실패해도 호출부로 예외를 올리지 않는다.

    `start_observation` 만 감싸는 것으로는 부족하다. 직렬화 실패, 익스포터 오류,
    `shutdown()` 이후 호출 등으로 `update()` 자체가 터질 수 있고, 그러면 **이미 성공한**
    LLM 응답이 요청 실패로 바뀐다. 스트리밍 경로에서는 `__aexit__` 를 뚫고 나가
    `chain.py` 의 대화 저장·쿼터 증가까지 건너뛰게 만든다.
    """
    try:
        span.update(**kw)
    except Exception as e:
        logger.warning("Langfuse 스팬 갱신 실패 — 무시합니다: %s", e)


def safe_end(span) -> None:
    """스팬 종료. 실패해도 호출부로 예외를 올리지 않는다."""
    try:
        span.end()
    except Exception as e:
        logger.warning("Langfuse 스팬 종료 실패 — 무시합니다: %s", e)


def flush() -> None:
    """전송 대기 중인 이벤트를 밀어낸다. 짧게 끝나는 스크립트·서버 종료 시 필요하다."""
    c = client()
    if c is None:
        return
    try:
        c.flush()
    except Exception as e:
        logger.warning("Langfuse flush 실패: %s", e)


def shutdown() -> None:
    """전송을 밀어내고 클라이언트를 정리한다. 서버·스크립트 종료 시 호출한다.

    래치를 되돌린다. 그러지 않으면 종료 후 시작된 스팬(진행 중 요청, 백그라운드 작업,
    같은 프로세스에서 두 번째 lifespan)이 정리된 클라이언트에 붙어 조용히 유실된다.
    """
    global _client, _initialized
    c = client()
    if c is not None:
        try:
            c.shutdown()
        except Exception as e:
            logger.warning("Langfuse shutdown 실패: %s", e)
    with _init_lock:
        _client, _initialized = None, False


def usage_details(usage) -> dict:
    """`_Usage` → Langfuse `usage_details`.

    `input` 은 캐시 적중분을 제외한 값이다(`core/llm.py` 의 `_Usage` 참조).
    0 인 항목은 보내지 않아 UI 를 어지럽히지 않는다.
    """
    d = {"input": usage.input_tokens, "output": usage.output_tokens}
    for key in ("cache_read_input_tokens", "cache_write_tokens", "reasoning_tokens"):
        v = getattr(usage, key, 0)
        if v:
            d[key] = v
    return d
