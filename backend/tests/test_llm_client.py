"""core/llm.py 회귀 테스트 — Langfuse 계측을 넣기 전의 동작을 고정한다.

계측 후에도 이 테스트가 그대로 통과해야 한다(제약 C3: 기존 동작 불변).
키·네트워크·DB 없이 httpx.MockTransport 로 전 경로를 태운다.
"""
import json

import httpx
import pytest

from core import llm
from core.config import settings
from tests.conftest import sse


def _chat_response(text="4", usage=None):
    body = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


# ---------------------------------------------------------------- 요청 본문

@pytest.mark.parametrize("param,other", [
    ("max_tokens", "max_completion_tokens"),
    ("max_completion_tokens", "max_tokens"),
])
def test_요청_본문에_설정된_토큰_파라미터_이름을_쓴다(mock_llm, monkeypatch, param, other):
    """추론 모델은 max_completion_tokens 를, 호환 엔드포인트는 max_tokens 를 요구한다.

    설정값을 그대로 단정하면 개발자 로컬 .env 에 따라 테스트 의미가 달라지고,
    정작 잡아야 할 "이름을 잘못 고른" 버그를 못 잡는다. 두 값을 모두 명시로 검증한다.
    """
    monkeypatch.setattr(settings, "llm_max_tokens_param", param)
    rec = mock_llm.install(lambda req: _chat_response())
    llm.client.messages.create(messages=[{"role": "user", "content": "hi"}], max_tokens=77)

    body = rec.last_body
    assert body[param] == 77
    assert other not in body   # 둘 다 보내면 400 이 된다


def test_system_은_첫_메시지로_병합된다(mock_llm):
    rec = mock_llm.install(lambda req: _chat_response())
    llm.client.messages.create(messages=[{"role": "user", "content": "q"}], system="너는 조수다")

    msgs = rec.last_body["messages"]
    assert msgs[0] == {"role": "system", "content": "너는 조수다"}
    assert msgs[1]["role"] == "user"


def test_anthropic_캐시블록_형식의_system_도_문자열로_평탄화된다(mock_llm):
    """cached_system() 이 리스트를 돌려주는 구현으로 되돌아가도 깨지지 않아야 한다."""
    rec = mock_llm.install(lambda req: _chat_response())
    llm.client.messages.create(
        messages=[{"role": "user", "content": "q"}],
        system=[{"type": "text", "text": "앞"}, {"type": "text", "text": "뒤"}])

    assert rec.last_body["messages"][0]["content"] == "앞뒤"


def test_system_이_없으면_system_메시지를_넣지_않는다(mock_llm):
    rec = mock_llm.install(lambda req: _chat_response())
    llm.client.messages.create(messages=[{"role": "user", "content": "q"}])

    assert [m["role"] for m in rec.last_body["messages"]] == ["user"]


def test_스트리밍_요청에만_stream_옵션이_붙는다(mock_llm):
    rec = mock_llm.install(lambda req: _chat_response())
    llm.client.messages.create(messages=[{"role": "user", "content": "q"}])
    assert "stream" not in rec.last_body

    rec = mock_llm.install(lambda req: httpx.Response(200, content=sse("[DONE]")))
    stream = llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}])
    assert stream._body["stream"] is True
    assert stream._body["stream_options"] == {"include_usage": True}


# ---------------------------------------------------------------- T1 동기 usage

def test_T1_동기_호출의_usage_매핑(mock_llm):
    mock_llm.install(lambda req: _chat_response("4", usage={
        "prompt_tokens": 33, "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 12, "cache_write_tokens": 3},
        "completion_tokens_details": {"reasoning_tokens": 5},
    }))
    m = llm.client.messages.create(messages=[{"role": "user", "content": "2+2"}])

    assert m.content[0].text == "4"
    assert m.usage.input_tokens == 21          # prompt_tokens 33 - cached 12 (F5 참조)
    assert m.usage.output_tokens == 7
    assert m.usage.cache_read_input_tokens == 12
    assert m.usage.cache_write_tokens == 3
    assert m.usage.reasoning_tokens == 5


def test_usage_가_아예_없어도_0_으로_떨어지고_예외가_없다(mock_llm):
    mock_llm.install(lambda req: _chat_response("ok"))
    m = llm.client.messages.create(messages=[{"role": "user", "content": "q"}])

    assert m.usage.input_tokens == 0 and m.usage.output_tokens == 0
    assert m.usage.cache_read_input_tokens == 0 and m.usage.reasoning_tokens == 0


def test_content_가_null_이면_빈_문자열이_된다(mock_llm):
    """추론 모델이 예산을 다 쓰면 content 가 null 로 온다 — 그때 터지지 않아야 한다."""
    mock_llm.install(lambda req: _chat_response(None))
    m = llm.client.messages.create(messages=[{"role": "user", "content": "q"}])

    assert m.content[0].text == ""


def test_동기_호출의_4xx_는_예외로_올라온다(mock_llm):
    mock_llm.install(lambda req: httpx.Response(400, json={"error": {"message": "bad"}}))
    with pytest.raises(httpx.HTTPStatusError):
        llm.client.messages.create(messages=[{"role": "user", "content": "q"}])


# ---------------------------------------------------------------- T2/T3 스트리밍

def _stream_chunks(*, with_usage: bool):
    """OpenAI 호환 SSE 조각. with_usage=False 는 include_usage 를 무시하는 엔드포인트."""
    lines = [
        json.dumps({"choices": [{"delta": {"content": "퀵"}}]}),
        json.dumps({"choices": [{"delta": {"content": "정렬"}}]}),
        json.dumps({"choices": [{"delta": {}}]}),            # 내용 없는 조각
    ]
    if with_usage:
        lines.append(json.dumps({"choices": [], "usage": {
            "prompt_tokens": 41, "completion_tokens": 33,
            "prompt_tokens_details": {"cached_tokens": 8},
            "completion_tokens_details": {"reasoning_tokens": 0},
        }}))
    lines.append("[DONE]")
    return sse(*lines)


async def test_T2_스트리밍_usage_가_수신된다(mock_llm):
    mock_llm.install(lambda req: httpx.Response(200, content=_stream_chunks(with_usage=True)))

    got = []
    async with llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}]) as st:
        async for d in st.text_stream:
            got.append(d)
        fin = await st.get_final_message()

    assert got == ["퀵", "정렬"]
    assert fin.content[0].text == "퀵정렬"
    assert fin.usage.input_tokens == 33        # prompt_tokens 41 - cached 8
    assert fin.usage.output_tokens == 33
    assert fin.usage.cache_read_input_tokens == 8


async def test_T3_usage_청크가_없으면_0_이_되고_예외는_없다(mock_llm):
    """G2 실패 모드의 의도적 재현 — 조용히 0 이 되는 상황을 테스트가 붙잡아 둔다."""
    mock_llm.install(lambda req: httpx.Response(200, content=_stream_chunks(with_usage=False)))

    async with llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}]) as st:
        async for _ in st.text_stream:
            pass
        fin = await st.get_final_message()

    assert fin.content[0].text == "퀵정렬"          # 답변은 정상
    assert fin.usage.input_tokens == 0              # 토큰만 조용히 0
    assert fin.usage.output_tokens == 0


async def test_get_final_message_를_async_with_안에서_부르는_순서가_전제다(mock_llm):
    """chain.py 가 이 순서로 호출한다. 깨지면 토큰이 유실된다."""
    mock_llm.install(lambda req: httpx.Response(200, content=_stream_chunks(with_usage=True)))

    async with llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}]) as st:
        async for _ in st.text_stream:
            pass
        inside = (await st.get_final_message()).usage.output_tokens
    assert inside == 33


async def test_T4_스트림을_중간에_끊어도_클라이언트가_닫힌다(mock_llm):
    """SSE 클라이언트 이탈 재현. 계측 후에는 여기서 스팬도 닫혀야 한다."""
    mock_llm.install(lambda req: httpx.Response(200, content=_stream_chunks(with_usage=True)))

    stream = llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}])
    async with stream as st:
        async for _ in st.text_stream:
            break                                    # 첫 조각만 받고 이탈
    assert stream._client.is_closed


async def test_스트림_도중_예외가_나도_클라이언트가_닫힌다(mock_llm):
    mock_llm.install(lambda req: httpx.Response(200, content=_stream_chunks(with_usage=True)))

    stream = llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}])
    with pytest.raises(RuntimeError):
        async with stream as st:
            async for _ in st.text_stream:
                raise RuntimeError("소비자 쪽 폭발")
    assert stream._client.is_closed


async def test_스트림_시작이_4xx_면_예외가_오르고_클라이언트가_남지_않는다(mock_llm):
    """__aenter__ 가 실패하면 __aexit__ 가 호출되지 않는다 — 누수 여부를 고정한다."""
    mock_llm.install(lambda req: httpx.Response(400, json={"error": {"message": "bad"}}))

    stream = llm.aclient.messages.stream(messages=[{"role": "user", "content": "q"}])
    with pytest.raises(httpx.HTTPStatusError):
        async with stream:
            pass
    assert stream._client.is_closed


# ---------------------------------------------------------------- 리뷰 반영분

def test_F4_토큰_파라미터_이름은_허용된_두_값만_받는다():
    """오타가 들어가면 호환 엔드포인트가 조용히 무시해 출력 상한이 사라진다."""
    import pydantic
    from core.config import Settings

    with pytest.raises(pydantic.ValidationError):
        Settings(database_url="postgresql://x/y", llm_max_tokens_param="max_token")


def test_F5_input_tokens_는_캐시_적중분을_제외한다(mock_llm):
    """OpenAI prompt_tokens 는 cached_tokens 를 포함하지만, 이 래퍼가 흉내내는
    Anthropic 의미에서는 제외다. 소비처가 in + cache + out 을 더해 쓰므로
    그대로 두면 캐시 적중분이 이중 계산된다."""
    mock_llm.install(lambda req: _chat_response("ok", usage={
        "prompt_tokens": 3000, "completion_tokens": 100,
        "prompt_tokens_details": {"cached_tokens": 2500},
    }))
    u = llm.client.messages.create(messages=[{"role": "user", "content": "q"}]).usage

    assert u.cache_read_input_tokens == 2500
    assert u.input_tokens == 500                       # 3000 - 2500
    assert u.input_tokens + u.cache_read_input_tokens == 3000   # 합이 원본과 같다


def test_F5_캐시를_보고하지_않는_엔드포인트에서는_input_tokens_가_그대로다(mock_llm):
    mock_llm.install(lambda req: _chat_response("ok", usage={
        "prompt_tokens": 3000, "completion_tokens": 100}))
    u = llm.client.messages.create(messages=[{"role": "user", "content": "q"}]).usage

    assert u.input_tokens == 3000 and u.cache_read_input_tokens == 0
