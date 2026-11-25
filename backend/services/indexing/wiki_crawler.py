"""MediaWiki API로 카테고리 순회 → 섹션 단위 청킹. yt-dlp 같은 스크래핑 없음."""
import re
import asyncio
import random
import time
import httpx

from core import observability as obs
from core.config import settings

API = "https://en.wikipedia.org/w/api.php"
MAX_CHUNK_CHARS = 3200  # ≈ 800 tokens


def _headers() -> dict:
    return {"User-Agent": settings.wiki_user_agent}


# 전역 요청 간격 제어. Wikimedia 는 동시성이 아니라 **요청 빈도**를 본다.
#
# 락을 import 시점에 만들면 안 된다. `asyncio.Lock()` 은 처음 쓰일 때의 이벤트
# 루프에 묶이고, loader 는 **과목마다 `asyncio.run()` 을 새로 부른다.** 그러면
# 두 번째 과목에서 `RuntimeError: ... is bound to a different event loop` 로 죽는다.
# 실측(2026-11-13): 지금까지 1과목만 인덱싱해 왔기 때문에 드러나지 않았고,
# 6과목 인덱싱의 두 번째 과목(os)에서 처음 터졌다.
#
# `_last_at` 은 monotonic 타임스탬프라 루프가 바뀌어도 유효하다 — 그래서 요청
# 간격은 루프를 넘어서도 실제로 지켜진다.
_throttle: asyncio.Lock | None = None
_throttle_loop: asyncio.AbstractEventLoop | None = None
_last_at = 0.0


def _get_throttle() -> asyncio.Lock:
    """현재 실행 중인 루프에 묶인 락. 루프가 바뀌면 새로 만든다."""
    global _throttle, _throttle_loop
    loop = asyncio.get_running_loop()
    if _throttle is None or _throttle_loop is not loop:
        _throttle, _throttle_loop = asyncio.Lock(), loop
    return _throttle


async def _get(client: httpx.AsyncClient, params: dict) -> httpx.Response:
    """간격을 지켜 요청하고, 429/503 은 Retry-After 를 따라 재시도한다."""
    global _last_at
    resp = None
    for attempt in range(settings.wiki_max_retries):
        async with _get_throttle():    # 잠금을 들고 기다려 전역 간격을 보장한다
            wait = settings.wiki_min_interval - (time.monotonic() - _last_at)
            if wait > 0:
                await asyncio.sleep(wait)
            _last_at = time.monotonic()
        resp = await client.get(API, params=params)
        if resp.status_code not in (429, 503):
            return resp
        if attempt + 1 < settings.wiki_max_retries:
            delay = float(resp.headers.get("retry-after") or 2 ** attempt)
            await asyncio.sleep(min(delay, 30))
    return resp


def _json(r: httpx.Response) -> dict:
    """MediaWiki 응답을 JSON 으로. 거부당하면 **원인별로** 분명히 알려준다.

    그대로 `r.json()` 을 부르면 `JSONDecodeError: Expecting value` 만 남아
    403(UA 정책)인지 429(요청 빈도)인지 구분할 수 없다 — 실제로 두 번 헤맸다.
    """
    if r.status_code == 429:
        raise RuntimeError(
            f"MediaWiki 레이트 리밋 (429): {r.text[:160]} — 재시도 "
            f"{settings.wiki_max_retries}회를 모두 소진했다. "
            f"wiki_min_interval(현재 {settings.wiki_min_interval}s)을 늘리거나 "
            f"wiki_concurrency(현재 {settings.wiki_concurrency})를 낮출 것.")
    if r.status_code == 403:
        raise RuntimeError(
            f"MediaWiki 접근 거부 (403): {r.text[:160]} — 로봇 정책"
            f"(https://w.wiki/4wJS)은 **연락처를 포함한** User-Agent 를 요구한다. "
            f"settings.wiki_user_agent 를 확인할 것.")
    if r.status_code >= 400 or "json" not in r.headers.get("content-type", ""):
        raise RuntimeError(
            f"MediaWiki 예상 밖 응답 (status={r.status_code}, "
            f"content-type={r.headers.get('content-type')}): {r.text[:200]}")
    return r.json()


async def category_members(client: httpx.AsyncClient, cat: str, depth: int = 2,
                           seen=None, cap: int | None = None) -> set[str]:
    """카테고리 순회. `cap` 이 차면 멈춘다 — 필요한 건 limit 개인데 전수 순회는
    요청을 수백 건 쓰고 429 를 부른다 (Algorithms depth 2 는 후보 2,886건)."""
    seen = seen if seen is not None else set()
    titles, subcats, cont = set(), [], {}
    while True:
        r = await _get(client, {
            "action": "query", "list": "categorymembers", "cmtitle": cat,
            "cmlimit": 500, "cmtype": "page|subcat", "format": "json", **cont})
        data = _json(r)
        for m in data["query"]["categorymembers"]:
            if m["ns"] == 14:
                subcats.append(m["title"])
            else:
                titles.add(m["title"])
        if "continue" not in data or (cap and len(titles) >= cap):
            break
        cont = data["continue"]
    if depth > 1:
        for sc in subcats:
            if cap and len(titles) >= cap:
                break
            if sc not in seen:
                seen.add(sc)
                titles |= await category_members(client, sc, depth - 1, seen, cap)
    return titles


async def fetch_extract(client: httpx.AsyncClient, title: str) -> str | None:
    r = await _get(client, {
        "action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
        "format": "json", "redirects": 1})
    pages = _json(r)["query"]["pages"]
    page = next(iter(pages.values()))
    return page.get("extract")


def chunk_by_section(title: str, text: str) -> list[dict]:
    """'== Section ==' 경계로 자르고 제목 경로를 메타로 남긴다."""
    parts = re.split(r"\n(={2,4})\s*(.+?)\s*\1\n", text)
    chunks, path = [], [title]
    body = parts[0]
    def emit(p, b):
        b = b.strip()
        if len(b) < 200:  # 너무 짧은 섹션은 버림
            return
        for i in range(0, len(b), MAX_CHUNK_CHARS):
            chunks.append({"section_path": " > ".join(p), "content": b[i:i + MAX_CHUNK_CHARS]})
    emit(path, body)
    for i in range(1, len(parts), 3):
        level, heading, body = len(parts[i]), parts[i + 1], parts[i + 2]
        if heading in ("See also", "References", "External links", "Notes", "Further reading"):
            continue
        path = path[:level - 1] + [heading]
        emit(path, body)
    return chunks


async def crawl_subject(subject: str, categories: list[str], limit: int = 350):
    with obs.observe("wiki.crawl", as_type="tool",
                     input={"subject": subject, "categories": categories, "limit": limit}) as span:
        async with httpx.AsyncClient(headers=_headers(), timeout=30) as client:
            titles = set()
            # cap 은 **카테고리마다** 적용한다. 전역 cap 을 for 문 앞에서 검사하면
            # 첫 카테고리가 cap 을 넘기는 순간 나머지가 통째로 건너뛰어진다.
            # 실측(2026-11-13): Algorithms 가 1,137건으로 cap(1050)을 넘겨
            # `Category:Data structures` 가 **한 번도 크롤링되지 않았고**
            # Hash table·Linked list 가 전멸했다.
            per_cat = max(1, (limit * 3) // max(len(categories), 1))
            for c in categories:
                titles |= await category_members(client, c, depth=2, cap=per_cat)
            found = len(titles)
            # 알파벳 순 앞에서 자르면 코퍼스가 편향된다. 실측(2026-11-13): 후보 1,137건에서
            # limit=350 을 이렇게 뽑으니 제목 첫 글자가 A~E 뿐이었고 'Quicksort' 는
            # 애초에 들어올 수 없었다. 시드 고정 표본으로 바꿔 재현성은 유지한다.
            pool = sorted(titles)
            sampled = len(pool) > limit
            if sampled:
                pool = sorted(random.Random(settings.wiki_sample_seed).sample(pool, limit))
            titles = pool
            sem = asyncio.Semaphore(settings.wiki_concurrency)
            async def one(t):
                async with sem:
                    ext = await fetch_extract(client, t)
                    if not ext:
                        return None
                    return {"title": t, "subject": subject,
                            "url": f"https://en.wikipedia.org/wiki/{t.replace(' ', '_')}",
                            "chunks": chunk_by_section(t, ext)}
            docs = [d for d in await asyncio.gather(*[one(t) for t in titles]) if d]
        chunks = sum(len(d["chunks"]) for d in docs)
        obs.safe_update(
            span, output={"docs": len(docs), "chunks": chunks},
            metadata={"titles_found": found, "titles_taken": len(titles),
                      # 본문이 없어 버려진 문서 수 — 많으면 카테고리 선택이 나쁘다는 신호
                      "dropped_no_extract": len(titles) - len(docs),
                      "concurrency": settings.wiki_concurrency,
                      "min_interval_s": settings.wiki_min_interval,
                      "sampled": sampled, "sample_seed": settings.wiki_sample_seed,
                      "avg_chunks_per_doc": round(chunks / len(docs), 1) if docs else 0})
        return docs


async def crawl_titles(subject: str, titles: list[str]):
    """카테고리 순회 없이 **제목 목록으로 직접** 가져온다.

    왜 이 경로가 필요한가 (2026-11-13 실측): 카테고리 순회로는 CS 교과 개념을
    모을 수 없다. `Stack (abstract data type)`, `Queue (abstract data type)`,
    `Binary search tree`, `Heapsort` 는 `Category:Algorithms` 와
    `Category:Data structures` **둘 다 depth 2 에서 도달 불가**이고, depth 를
    올리면 후보가 폭발하면서 주제 오염(`2010 flash crash`, `Andy Lomas`,
    `Aromaticity (cheminformatics)`)이 더 심해진다.

    시드 목록은 `services/glossary/concepts.py` 를 쓴다 — 용어사전 키 집합과
    같은 목록이어야 평가 수치가 해석 가능하다 (코퍼스에 없는 개념 때문의 실패와
    검색 품질 문제를 구분할 수 없게 되므로).

    요청 수도 크게 줄어든다: 순회 수백 건 → 제목당 1건.
    """
    with obs.observe("wiki.crawl_titles", as_type="tool",
                     input={"subject": subject, "titles": len(titles)}) as span:
        async with httpx.AsyncClient(headers=_headers(), timeout=30) as client:
            sem = asyncio.Semaphore(settings.wiki_concurrency)

            async def one(t):
                async with sem:
                    ext = await fetch_extract(client, t)
                    if not ext:
                        return None
                    return {"title": t, "subject": subject,
                            "url": f"https://en.wikipedia.org/wiki/{t.replace(' ', '_')}",
                            "chunks": chunk_by_section(t, ext)}

            docs = [d for d in await asyncio.gather(*[one(t) for t in titles]) if d]
        chunks = sum(len(d["chunks"]) for d in docs)
        missing = sorted(set(titles) - {d["title"] for d in docs})
        obs.safe_update(
            span, output={"docs": len(docs), "chunks": chunks},
            # 본문을 못 받은 제목은 **이름까지** 남긴다 — 시드 목록의 오타나
            # 개명을 고치는 것이 유일한 해결책이므로 무엇인지 알아야 한다.
            metadata={"requested": len(titles), "missing": missing,
                      "avg_chunks_per_doc": round(chunks / len(docs), 1) if docs else 0})
        return docs
