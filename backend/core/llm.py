"""무료 LLM API 클라이언트 (기본: Google Gemini 무료 티어, OpenAI 호환 엔드포인트).

기존 core.anthropic 과 동일한 인터페이스를 제공하므로 호출부는 import 만 바꾸면 된다:
    client.messages.create(...) / aclient.messages.stream(...) / MODEL / cached_system
LLM_BASE_URL·LLM_MODEL 만 바꾸면 Groq, OpenRouter 등 다른 OpenAI 호환 API로 교체 가능.
"""
import json
import sys
from datetime import datetime, timezone

import httpx

from core import observability as obs
from core.config import settings

MODEL = settings.llm_model
_BASE = settings.llm_base_url.rstrip("/")

# 테스트에서 httpx.MockTransport 를 끼워 넣기 위한 훅. None 이면 httpx 기본 transport.
# 운영 동작은 None 일 때와 완전히 동일하다.
_transport = None


def _sync_client() -> httpx.Client:
    return httpx.Client(transport=_transport, timeout=120)


def _async_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=_transport, timeout=httpx.Timeout(120, connect=10))


def cached_system(text: str) -> str:
    """Anthropic 프롬프트 캐싱 블록 호환용 — 원문 그대로 반환한다.

    OpenAI 는 캐싱을 자동 적용하므로 cache_control 블록이 필요 없다.
    적중량은 usage.cache_read_input_tokens 로 확인한다.
    """
    return text


def _headers() -> dict:
    return {"Authorization": f"Bearer {settings.llm_api_key}"}


def _to_openai(system, messages: list[dict], model: str, max_tokens: int, stream: bool = False) -> dict:
    if isinstance(system, list):  # anthropic 캐시 블록 형식([{"type":"text","text":...}]) 호환
        system = "".join(b.get("text", "") for b in system)
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    body = {"model": model, "messages": msgs, settings.llm_max_tokens_param: max_tokens}
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    return body


class _Usage:
    def __init__(self, u: dict | None):
        u = u or {}
        self.output_tokens = u.get("completion_tokens", 0)
        # OpenAI 는 프롬프트 캐싱을 자동 적용하고 적중량을 prompt_tokens_details 로 보고한다.
        # 캐싱을 보고하지 않는 호환 엔드포인트에서는 0 이 된다.
        pd = u.get("prompt_tokens_details") or {}
        self.cache_read_input_tokens = pd.get("cached_tokens", 0)
        # 의미 정렬: OpenAI 의 prompt_tokens 는 cached_tokens 를 **포함**하지만,
        # 이 래퍼가 흉내내는 Anthropic 의 input_tokens 는 캐시 적중분을 **제외**한다.
        # 소비처(chain.py 의 done 이벤트, Flutter 의 "in · cache · out" 표시)가 둘을 더해
        # 쓰므로 그대로 두면 캐시 적중분이 이중 계산된다. 단가도 캐시 적중분이 더 싸므로
        # 분리해 두는 쪽이 비용 계산에도 맞다.
        self.input_tokens = max(u.get("prompt_tokens", 0) - self.cache_read_input_tokens, 0)
        self.cache_write_tokens = pd.get("cache_write_tokens", 0)
        cd = u.get("completion_tokens_details") or {}
        self.reasoning_tokens = cd.get("reasoning_tokens", 0)


class _TextBlock:
    def __init__(self, text: str):
        self.text = text


class _Message:
    def __init__(self, text: str, usage: dict | None):
        self.content = [_TextBlock(text)]
        self.usage = _Usage(usage)


class _Messages:
    def create(self, *, messages: list[dict], model: str = "", max_tokens: int = 1024, system=None) -> _Message:
        body = _to_openai(system, messages, model or MODEL, max_tokens)
        span = obs.start_observation(
            "llm.create", as_type="generation", model=body["model"],
            model_parameters={settings.llm_max_tokens_param: max_tokens},
            input=body["messages"])
        try:
            with _sync_client() as c:
                r = c.post(f"{_BASE}/chat/completions", headers=_headers(), json=body)
            r.raise_for_status()
            d = r.json()
            msg = _Message(d["choices"][0]["message"]["content"] or "", d.get("usage"))
            obs.safe_update(span, output=msg.content[0].text,
                            usage_details=obs.usage_details(msg.usage),
                            metadata=obs.usage_metadata(msg.usage) or None)
            return msg
        except BaseException as e:
            obs.safe_update(span, level="ERROR", status_message=f"{type(e).__name__}: {e}")
            raise
        finally:
            # 성공·실패·취소 어느 경로로도 스팬을 닫는다 (게이트 G4)
            obs.safe_end(span)


class _AsyncStream:
    def __init__(self, body: dict):
        self._body = body
        self._usage: dict | None = None
        self._text = ""
        self._span = obs.NULL_SPAN
        self._completed = False          # 스트림을 끝까지 읽었는가 (중단과 구분)
        self._started_at: datetime | None = None
        self._first_token_at: datetime | None = None

    async def __aenter__(self):
        # __aenter__ 가 예외로 끝나면 __aexit__ 는 호출되지 않는다.
        # 열어 둔 것(클라이언트·스팬)은 여기서 직접 닫는다.
        self._span = obs.start_observation(
            "llm.stream", as_type="generation", model=self._body["model"],
            model_parameters={k: v for k, v in self._body.items()
                              if k in ("max_tokens", "max_completion_tokens", "stream")},
            input=self._body["messages"])
        self._started_at = datetime.now(timezone.utc)
        self._client = _async_client()
        ctx, entered = None, False
        try:
            ctx = self._client.stream("POST", f"{_BASE}/chat/completions",
                                      headers=_headers(), json=self._body)
            self._resp = await ctx.__aenter__()
            entered = True
            if self._resp.status_code >= 400:
                await self._resp.aread()
                self._resp.raise_for_status()
        except BaseException:
            # ctx 정리가 실패해도 클라이언트와 스팬은 반드시 닫는다
            try:
                if entered:
                    await ctx.__aexit__(*sys.exc_info())
            finally:
                try:
                    await self._client.aclose()
                finally:
                    self._end_span(sys.exc_info())
            raise
        self._ctx = ctx
        return self

    async def __aexit__(self, *exc):
        try:
            await self._ctx.__aexit__(*exc)
        finally:
            try:
                await self._client.aclose()
            finally:
                # 정상 종료·예외·클라이언트 중도 이탈 전부 이 경로를 지난다 (게이트 G4)
                self._end_span(exc)

    def _end_span(self, exc) -> None:
        usage = _Usage(self._usage)
        kw: dict = {"output": self._text, "usage_details": obs.usage_details(usage)}
        extra = obs.usage_metadata(usage)
        if extra:
            kw["metadata"] = extra
        if self._first_token_at is not None:
            # completion_start_time 은 넘기지만 Langfuse v2 읽기에서 되읽히지 않는 것을
            # 확인했다(2026-11-12). 검증되지 않은 필드에 의존하지 않도록 직접 계산한
            # 값을 metadata 에도 남긴다.
            kw["completion_start_time"] = self._first_token_at
            if self._started_at is not None:
                kw["metadata"] = {
                    "time_to_first_token_s": round(
                        (self._first_token_at - self._started_at).total_seconds(), 3)}
        if exc and exc[0] is not None:
            kw["level"] = "ERROR"
            kw["status_message"] = f"{exc[0].__name__}: {exc[1]}"
        elif self._usage is None and self._completed:
            # 끝까지 읽었는데 usage 가 없다 = 엔드포인트가 include_usage 를 무시했다.
            # G2 실패 모드다. 조용한 0 은 디버깅을 불가능하게 만들므로 스팬에 드러낸다.
            kw["level"] = "WARNING"
            kw["status_message"] = "usage 청크 미수신 — include_usage 미지원으로 토큰 집계 불가"
        elif self._usage is None:
            # 소비자가 먼저 끊은 경우. 흔한 일(사용자 이탈)이므로 경고로 올리지 않는다 —
            # 올리면 진짜 G2 신호가 잡음에 묻힌다.
            kw.setdefault("metadata", {})["stream_aborted"] = True
        obs.safe_update(self._span, **kw)
        obs.safe_end(self._span)

    @property
    def text_stream(self):
        return self._iter()

    async def _iter(self):
        async for line in self._resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                self._usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                delta = (ch.get("delta") or {}).get("content")
                if delta:
                    if self._first_token_at is None:
                        self._first_token_at = datetime.now(timezone.utc)
                    self._text += delta
                    yield delta
        # 소비자가 중간에 끊으면 yield 지점에서 GeneratorExit 가 올라와 여기에 닿지 않는다.
        self._completed = True

    async def get_final_message(self) -> _Message:
        return _Message(self._text, self._usage)


class _AsyncMessages:
    def stream(self, *, messages: list[dict], model: str = "", max_tokens: int = 1024, system=None) -> _AsyncStream:
        return _AsyncStream(_to_openai(system, messages, model or MODEL, max_tokens, stream=True))


class _Client:
    messages = _Messages()


class _AsyncClient:
    messages = _AsyncMessages()


client = _Client()
aclient = _AsyncClient()
