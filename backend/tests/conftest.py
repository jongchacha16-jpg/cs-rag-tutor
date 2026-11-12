import httpx
import pytest

from core import llm


@pytest.fixture
def mock_llm(monkeypatch):
    """httpx.MockTransport 를 core.llm 에 끼워 넣고, 마지막 요청을 들여다볼 수 있게 한다.

    키·네트워크 없이 core/llm.py 전 경로를 태우기 위한 장치다.
    """
    class Recorder:
        requests: list[httpx.Request] = []

        def install(self, handler):
            self.requests = []

            def wrapped(request: httpx.Request) -> httpx.Response:
                self.requests.append(request)
                return handler(request)

            monkeypatch.setattr(llm, "_transport", httpx.MockTransport(wrapped))
            return self

        @property
        def last_body(self) -> dict:
            import json
            return json.loads(self.requests[-1].content)

    return Recorder()


def sse(*lines: str) -> bytes:
    """SSE 본문 생성. 각 줄은 'data: …' 형태로 감싼다."""
    return "".join(f"data: {l}\n\n" for l in lines).encode()
