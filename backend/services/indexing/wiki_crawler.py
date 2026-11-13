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
_throttle = asyncio.Lock()
_last_at = 0.0


async def _get(client: httpx.AsyncClient, params: dict) -> httpx.Response:
    """간격을 지켜 요청하고, 429/503 은 Retry-After 를 따라 재시도한다."""
    global _last_at
    resp = None
    for attempt in range(settings.wiki_max_retries):
        async with _throttle:          # 잠금을 들고 기다려 전역 간격을 보장한다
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
            # 필요한 수의 3배까지만 모은다 — 전수 순회는 요청 낭비이자 429 의 원인이다
            cap = limit * 3
            for c in categories:
                if len(titles) >= cap:
                    break
                titles |= await category_members(client, c, depth=2, cap=cap)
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
