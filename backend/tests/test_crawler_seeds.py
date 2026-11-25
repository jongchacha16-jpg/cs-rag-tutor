"""크롤 경로 회귀 테스트.

cap 루프 버그는 `Category:Data structures` 를 통째로 건너뛰어 Hash table·
Linked list 가 코퍼스에 한 건도 없는 상태로 몇 주를 보냈고, 주석 외에는
아무것도 그것을 막지 않았다. 여기서 고정한다.
"""
from contextlib import contextmanager

import pytest

from services.indexing import wiki_crawler as wc


@pytest.fixture
def no_network(monkeypatch):
    """본문 조회를 가로채 네트워크·스로틀을 없앤다."""
    async def fake_extract(client, title):
        # 'Empty …' 로 시작하는 제목은 본문이 없는 문서를 흉내 낸다
        if title.startswith("Empty"):
            return None
        return f"{title}\n\n" + ("x" * 400)
    monkeypatch.setattr(wc, "fetch_extract", fake_extract)


@pytest.fixture
def span_meta(monkeypatch):
    """스팬에 기록되는 metadata/output 을 들여다본다."""
    rec: dict = {}

    @contextmanager
    def fake_observe(name, **kw):
        yield object()

    monkeypatch.setattr(wc.obs, "observe", fake_observe)
    monkeypatch.setattr(wc.obs, "safe_update", lambda span, **kw: rec.update(kw))
    return rec


@pytest.fixture
def fake_members(monkeypatch):
    """카테고리별 제목 수를 지정할 수 있는 가짜 순회. 호출 내역을 남긴다."""
    def install(sizes: dict[str, int]):
        visited = []

        async def members(client, cat, depth=2, seen=None, cap=None):
            visited.append((cat, cap))
            return {f"{cat}/{i}" for i in range(sizes[cat])}

        monkeypatch.setattr(wc, "category_members", members)
        return visited
    return install


async def test_every_category_is_traversed_even_after_cap(fake_members, no_network,
                                                          span_meta):
    """회귀: 전역 cap 을 for 문 앞에서 검사하면 첫 카테고리가 cap 을 넘기는 순간
    나머지 카테고리가 통째로 건너뛰어진다.

    실측(2026-11-13): `Category:Algorithms` 가 1,137건으로 cap(350*3=1050)을
    넘겨 `Category:Data structures` 가 **한 번도 크롤링되지 않았다.**
    """
    visited = fake_members({"Category:Big": 5000, "Category:Small": 3})
    await wc.crawl_subject("algorithms", ["Category:Big", "Category:Small"], limit=10)

    # 두 카테고리가 **모두** 순회돼야 한다 — 구 코드는 Small 을 건너뛰었다
    assert [c for c, _ in visited] == ["Category:Big", "Category:Small"]
    # cap 은 카테고리마다 나뉘어 적용된다 (전역 하나가 아니라)
    assert [cap for _, cap in visited] == [15, 15]
    # 후보 풀에 두 카테고리가 모두 기여했다 (5000 + 3)
    assert span_meta["metadata"]["titles_found"] == 5003


async def test_small_category_survives_into_corpus(fake_members, no_network):
    """표본 추출이 일어나지 않는 규모에서는 작은 카테고리의 문서가 실제로 남는다.

    주의: 표본 추출이 일어나면 작은 카테고리는 비례적으로만 뽑힌다. 그건 버그가
    아니라 설계이고, limit 이 후보 수보다 작을 때의 당연한 결과다.
    """
    fake_members({"Category:Big": 20, "Category:Small": 3})
    docs = await wc.crawl_subject("algorithms",
                                  ["Category:Big", "Category:Small"], limit=100)
    assert len(docs) == 23
    assert any(d["title"].startswith("Category:Small/") for d in docs)
    assert any(d["title"].startswith("Category:Big/") for d in docs)


async def test_crawl_titles_fetches_seeds_directly(no_network):
    """시드 제목 경로: 카테고리 순회 없이 제목으로 직접 가져온다."""
    titles = ["Quicksort", "Hash table", "Stack (abstract data type)"]
    docs = await wc.crawl_titles("algorithms", titles)
    assert sorted(d["title"] for d in docs) == sorted(titles)
    assert all(d["subject"] == "algorithms" for d in docs)
    assert all(d["chunks"] for d in docs)
    assert any(d["url"].endswith("/Stack_(abstract_data_type)") for d in docs)


async def test_crawl_titles_reports_missing_titles(no_network, span_meta):
    """본문이 없는 시드는 조용히 사라지지 않고 메타에 **이름이** 남아야 한다 —
    시드 목록의 오타·개명을 고치는 것이 유일한 해결책이므로."""
    docs = await wc.crawl_titles("os", ["Deadlock", "Empty concept", "Virtual memory"])
    assert len(docs) == 2
    assert span_meta["metadata"]["missing"] == ["Empty concept"]
    assert span_meta["metadata"]["requested"] == 3


def test_throttle_survives_a_new_event_loop(monkeypatch):
    """회귀: 모듈 전역 `asyncio.Lock()` 은 첫 이벤트 루프에 묶인다.

    `loader.main` 은 **과목마다 `asyncio.run()` 을 새로 부르므로** 두 번째 과목에서
    `RuntimeError: <asyncio.locks.Lock ...> is bound to a different event loop` 로
    죽었다. 1과목만 인덱싱해 온 동안은 드러나지 않았고 6과목 인덱싱에서 터졌다.

    여기서는 스로틀을 타는 경로(`_get`)를 실제로 통과시켜야 의미가 있으므로
    `fetch_extract` 를 가로채지 않고 `client.get` 만 가짜로 만든다. 또 이 테스트는
    **동기 함수여야 한다** — `asyncio.run()` 을 두 번 부르는 것이 검증 대상이고,
    async 테스트는 이미 루프 안이라 그걸 할 수 없다.
    """
    import asyncio as aio

    class FakeResp:
        status_code = 200
        headers = {"content-type": "application/json"}

        def json(self):
            return {"query": {"pages": {"1": {"extract": "T\n\n" + "x" * 400}}}}

    async def fake_get(self, url, params=None):
        return FakeResp()

    monkeypatch.setattr("httpx.AsyncClient.get", fake_get)
    monkeypatch.setattr(wc.settings, "wiki_min_interval", 0.0)
    wc._throttle, wc._throttle_loop = None, None

    # 서로 다른 루프에서 두 번 — 구 코드는 두 번째에서 RuntimeError 였다
    d1 = aio.run(wc.crawl_titles("algorithms", ["Quicksort"]))
    d2 = aio.run(wc.crawl_titles("os", ["Virtual memory"]))
    assert len(d1) == 1 and len(d2) == 1
