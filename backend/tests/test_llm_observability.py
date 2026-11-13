"""Langfuse 계측 검증 — 가짜 클라이언트로 스팬 수명주기를 단정한다.

실제 Langfuse 서버에 붙지 않는다(핸드오프 §8.3). 검증 대상은 스팬의
개수·종료 여부·속성이고, trace_id 같은 비결정값에는 의존하지 않는다.
"""
import contextlib
import json

import httpx
import pytest

from core import llm
from core import observability as obs
from core.config import settings
from tests.conftest import sse


class FakeSpan:
    def __init__(self, name, attrs):
        self.name, self.attrs = name, attrs
        self.updates, self.ends = [], 0

    def update(self, **kw):
        self.updates.append(kw)
        return self

    def end(self, **_):
        self.ends += 1
        return self

    @property
    def merged(self) -> dict:
        out = {}
        for u in self.updates:
            out.update(u)
        return out


class FakeClient:
    def __init__(self):
        self.spans: list[FakeSpan] = []

    def start_observation(self, *, name, as_type="span", **kw):
        sp = FakeSpan(name, {"as_type": as_type, **kw})
        self.spans.append(sp)
        return sp

    @contextlib.contextmanager
    def start_as_current_observation(self, *, name, as_type="span", **kw):
        sp = FakeSpan(name, {"as_type": as_type, **kw})
        self.spans.append(sp)
        try:
            yield sp
        finally:
            sp.ends += 1

    def flush(self):
        pass

    def by_name(self, name) -> FakeSpan:
        for sp in self.spans:
            if sp.name == name:
                return sp
        raise AssertionError(f"{name} 스팬이 없다. 있는 것: {[s.name for s in self.spans]}")


@pytest.fixture
def lf(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(obs, "client", lambda: fake)
    return fake


def _chat_response(text="4", usage=None):
    body = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def _stream(*, with_usage: bool):
    lines = [json.dumps({"choices": [{"delta": {"content": c}}]}) for c in ("퀵", "정렬")]
    if with_usage:
        lines.append(json.dumps({"choices": [], "usage": {
            "prompt_tokens": 41, "completion_tokens": 33,
            "prompt_tokens_details": {"cached_tokens": 8}}}))
    lines.append("[DONE]")
    return sse(*lines)


# ---------------------------------------------------------------- C3 no-op

def test_C3_키가_없으면_스팬을_만들지_않고_동작은_그대로다(mock_llm):
    """conftest 가 LANGFUSE_* 를 비워 두므로 이 테스트는 실제 no-op 경로를 탄다."""
    assert settings.langfuse_public_key == ""
    assert obs.client() is None

    mock_llm.install(lambda req: _chat_response("4", usage={"prompt_tokens": 10, "completion_tokens": 2}))
    m = llm.client.messages.create(messages=[{"role": "user", "content": "q"}])

    assert m.content[0].text == "4"           # 결과 동일
    assert m.usage.input_tokens == 10
    assert obs.start_observation("x") is obs.NULL_SPAN


def test_NULL_SPAN_은_어떤_호출에도_터지지_않는다():
    obs.NULL_SPAN.update(output="x", usage_details={"input": 1}, level="ERROR").end()


# ---------------------------------------------------------------- 동기 경로

def test_동기_호출이_generation_스팬을_정확히_하나_남긴다(mock_llm, lf):
    mock_llm.install(lambda req: _chat_response("4", usage={
        "prompt_tokens": 33, "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 12},
        "completion_tokens_details": {"reasoning_tokens": 5}}))
    llm.client.messages.create(messages=[{"role": "user", "content": "2+2"}],
                               system="너는 조수다", max_tokens=600)

    assert len(lf.spans) == 1
    sp = lf.spans[0]
    assert sp.name == "llm.create"
    assert sp.attrs["as_type"] == "generation"
    assert sp.attrs["model"] == settings.llm_model
    assert sp.attrs["model_parameters"] == {settings.llm_max_tokens_param: 600}
    assert sp.attrs["input"][0]["role"] == "system"      # 실제로 보낸 메시지가 기록된다
    assert sp.ends == 1

    m = sp.merged
    assert m["output"] == "4"
    # usage_details 에는 '과금되는' 항목만 담는다.
    # input 은 캐시 적중분 제외(33-12), reasoning 은 completion_tokens 에 이미 포함돼 있어
    # 넣으면 이중 계산이고 빼면 과소 계상이므로 metadata 로 보낸다 (리뷰 F3).
    assert m["usage_details"] == {"input": 21, "output": 7, "cache_read_input_tokens": 12}
    assert m["metadata"] == {"reasoning_tokens": 5}


def test_동기_호출이_실패해도_스팬은_닫히고_ERROR_로_표시된다(mock_llm, lf):
    mock_llm.install(lambda req: httpx.Response(400, json={"error": {"message": "bad"}}))
    with pytest.raises(httpx.HTTPStatusError):
        llm.client.messages.create(messages=[{"role": "user", "content": "q"}])

    sp = lf.spans[0]
    assert sp.ends == 1
    assert sp.merged["level"] == "ERROR"
    assert "HTTPStatusError" in sp.merged["status_message"]


# ---------------------------------------------------------------- 스트리밍 경로

async def test_스트리밍이_generation_스팬을_하나_남기고_첫토큰_시각을_기록한다(mock_llm, lf):
    mock_llm.install(lambda req: httpx.Response(200, content=_stream(with_usage=True)))

    async with llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}]) as st:
        async for _ in st.text_stream:
            pass
        await st.get_final_message()

    assert len(lf.spans) == 1
    sp = lf.spans[0]
    assert sp.name == "llm.stream"
    assert sp.attrs["as_type"] == "generation"
    assert sp.ends == 1

    m = sp.merged
    assert m["output"] == "퀵정렬"
    assert m["usage_details"] == {"input": 33, "output": 33, "cache_read_input_tokens": 8}
    assert m["completion_start_time"] is not None      # 첫 토큰 도착 시각
    # Langfuse v2 읽기에서 completion_start_time 이 되읽히지 않는 것을 확인했으므로
    # 직접 계산한 값을 metadata 에도 남긴다 (플랫폼 필드에 의존하지 않는다)
    assert m["metadata"]["time_to_first_token_s"] >= 0
    assert "level" not in m                            # 정상 경로에는 level 을 달지 않는다


async def test_G2_usage_청크가_없으면_스팬에_WARNING_으로_드러난다(mock_llm, lf):
    """조용히 0 이 되는 것이 문제였다. 0 이라는 사실 자체를 스팬에 남긴다."""
    mock_llm.install(lambda req: httpx.Response(200, content=_stream(with_usage=False)))

    async with llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}]) as st:
        async for _ in st.text_stream:
            pass

    m = lf.spans[0].merged
    assert m["usage_details"] == {"input": 0, "output": 0}
    assert m["level"] == "WARNING"
    assert "usage" in m["status_message"]


async def test_G4_스트림을_중간에_끊어도_스팬이_닫힌다(mock_llm, lf):
    mock_llm.install(lambda req: httpx.Response(200, content=_stream(with_usage=True)))

    stream = llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}])
    async with stream as st:
        async for _ in st.text_stream:
            break                                    # 클라이언트 중도 이탈

    assert lf.spans[0].ends == 1
    assert stream._client.is_closed


async def test_G4_스트림_도중_예외에도_스팬이_닫히고_ERROR_가_남는다(mock_llm, lf):
    mock_llm.install(lambda req: httpx.Response(200, content=_stream(with_usage=True)))

    with pytest.raises(RuntimeError):
        async with llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}]) as st:
            async for _ in st.text_stream:
                raise RuntimeError("소비자 쪽 폭발")

    sp = lf.spans[0]
    assert sp.ends == 1
    assert sp.merged["level"] == "ERROR"
    assert "RuntimeError" in sp.merged["status_message"]


async def test_G4_스트림_시작이_4xx_여도_스팬이_닫힌다(mock_llm, lf):
    """__aenter__ 가 실패하면 __aexit__ 가 호출되지 않는다 — 스팬 누수 지점."""
    mock_llm.install(lambda req: httpx.Response(400, json={"error": {"message": "bad"}}))

    stream = llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}])
    with pytest.raises(httpx.HTTPStatusError):
        async with stream:
            pass

    assert len(lf.spans) == 1
    assert lf.spans[0].ends == 1
    assert lf.spans[0].merged["level"] == "ERROR"
    assert stream._client.is_closed


# ---------------------------------------------------------------- 실패 내성

def test_스팬_생성이_터져도_LLM_호출은_성공한다(mock_llm, monkeypatch):
    """관측은 앱을 깨뜨리지 않는다."""
    class Exploding:
        def start_observation(self, **_):
            raise RuntimeError("langfuse 장애")

    monkeypatch.setattr(obs, "client", lambda: Exploding())
    mock_llm.install(lambda req: _chat_response("4"))

    assert llm.client.messages.create(messages=[{"role": "user", "content": "q"}]).content[0].text == "4"


# ---------------------------------------------------------------- 리뷰 2차 반영분

class HostileSpan(FakeSpan):
    """update/end 가 터지는 스팬 — 관측이 앱을 깨뜨리지 않는지 확인한다."""

    def update(self, **kw):
        raise RuntimeError("직렬화 실패")

    def end(self, **_):
        raise RuntimeError("익스포터 오류")


class HostileClient(FakeClient):
    def start_observation(self, *, name, as_type="span", **kw):
        sp = HostileSpan(name, {"as_type": as_type, **kw})
        self.spans.append(sp)
        return sp


def test_F1_스팬_update_end_가_터져도_동기_호출은_성공한다(mock_llm, monkeypatch):
    monkeypatch.setattr(obs, "client", lambda: HostileClient())
    mock_llm.install(lambda req: _chat_response("4", usage={"prompt_tokens": 9, "completion_tokens": 1}))

    m = llm.client.messages.create(messages=[{"role": "user", "content": "q"}])
    assert m.content[0].text == "4"


async def test_F2_스팬_update_end_가_터져도_스트리밍이_정상_종료된다(mock_llm, monkeypatch):
    """터지면 __aexit__ 를 뚫고 나가 chain.py 의 대화 저장·쿼터 증가를 건너뛴다."""
    monkeypatch.setattr(obs, "client", lambda: HostileClient())
    mock_llm.install(lambda req: httpx.Response(200, content=_stream(with_usage=True)))

    got = []
    async with llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}]) as st:
        async for d in st.text_stream:
            got.append(d)
        fin = await st.get_final_message()

    assert got == ["퀵", "정렬"]                 # 스트림 정상
    assert fin.usage.output_tokens == 33         # 이후 코드(쿼터 증가 등)가 실행될 수 있다


def test_F3_shutdown_이_초기화_래치를_되돌린다(monkeypatch):
    """되돌리지 않으면 종료 후 시작된 스팬이 정리된 클라이언트에 붙어 유실된다."""
    monkeypatch.setattr(obs, "_client", object())
    monkeypatch.setattr(obs, "_initialized", True)

    obs.shutdown()

    assert obs._initialized is False and obs._client is None


def test_F3_client_는_한_번만_만들어_재사용한다(monkeypatch):
    calls = []
    monkeypatch.setattr(obs, "_client", None)
    monkeypatch.setattr(obs, "_initialized", False)
    monkeypatch.setattr(obs, "_build_client", lambda: calls.append(1) or "C")

    assert obs.client() == "C" and obs.client() == "C"
    assert len(calls) == 1


async def test_F5_소비자_중도_이탈은_경고가_아니라_metadata_로_표시된다(mock_llm, lf):
    """흔한 사용자 이탈을 WARNING 으로 올리면 진짜 G2 신호가 잡음에 묻힌다."""
    mock_llm.install(lambda req: httpx.Response(200, content=_stream(with_usage=True)))

    async with llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}]) as st:
        async for _ in st.text_stream:
            break

    m = lf.spans[0].merged
    assert "level" not in m                            # 경고 아님
    assert m["metadata"]["stream_aborted"] is True


async def test_F5_끝까지_읽었는데_usage_가_없으면_WARNING_이다(mock_llm, lf):
    """이쪽이 진짜 G2 실패 모드다 — include_usage 를 무시하는 엔드포인트."""
    mock_llm.install(lambda req: httpx.Response(200, content=_stream(with_usage=False)))

    async with llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}]) as st:
        async for _ in st.text_stream:
            pass

    m = lf.spans[0].merged
    assert m["level"] == "WARNING"
    assert "include_usage" in m["status_message"]
    assert "stream_aborted" not in m.get("metadata", {})


# ---------------------------------------------------------------- 리뷰 3차 반영분

def test_F1_trace_attributes_가_본문_예외를_덮지_않는다(monkeypatch):
    """@contextmanager 에 yield 가 둘이면 RuntimeError 로 실제 예외가 가려진다."""
    import langfuse

    @contextlib.contextmanager
    def fake_propagate(**kw):
        yield

    monkeypatch.setattr(obs, "client", lambda: FakeClient())
    monkeypatch.setattr(langfuse, "propagate_attributes", fake_propagate)

    with pytest.raises(ValueError, match="실제 LLM 오류"):
        with obs.trace_attributes(user_id="u1"):
            raise ValueError("실제 LLM 오류")


def test_F1_속성_전파_진입이_실패해도_본문은_실행된다(monkeypatch):
    import langfuse

    def boom(**kw):
        raise RuntimeError("langfuse 장애")

    monkeypatch.setattr(obs, "client", lambda: FakeClient())
    monkeypatch.setattr(langfuse, "propagate_attributes", boom)

    ran = []
    with obs.trace_attributes(user_id="u1"):
        ran.append(True)
    assert ran == [True]


def test_F2_소비자_이탈은_ERROR_가_아니라_aborted_로_표시된다(monkeypatch):
    """모든 중도 이탈이 ERROR 로 찍히면 진짜 오류 신호가 묻힌다."""
    fake = FakeClient()
    monkeypatch.setattr(obs, "client", lambda: fake)

    def gen():
        with obs.observe("x", as_type="chain"):
            yield 1
            yield 2

    g = gen()
    next(g)
    g.close()                       # GeneratorExit

    m = fake.by_name("x").merged
    assert "level" not in m
    assert m["metadata"] == {"aborted": True}


def test_F2_일반_예외는_여전히_ERROR_로_찍힌다(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(obs, "client", lambda: fake)

    with pytest.raises(ValueError):
        with obs.observe("y", as_type="chain"):
            raise ValueError("진짜 오류")

    assert fake.by_name("y").merged["level"] == "ERROR"


def test_F3_usage_details_는_과금_항목만_담고_나머지는_metadata_로():
    class U:
        input_tokens, output_tokens = 100, 500
        cache_read_input_tokens, cache_write_tokens, reasoning_tokens = 20, 7, 300

    assert obs.usage_details(U()) == {"input": 100, "output": 500,
                                      "cache_read_input_tokens": 20}
    assert obs.usage_metadata(U()) == {"reasoning_tokens": 300, "cache_write_tokens": 7}


def test_F5_shutdown_은_만들지_않은_클라이언트를_새로_만들지_않는다(monkeypatch):
    built = []
    monkeypatch.setattr(obs, "_client", None)
    monkeypatch.setattr(obs, "_initialized", False)
    monkeypatch.setattr(obs, "_build_client", lambda: built.append(1) or "C")

    obs.shutdown()
    assert built == []
