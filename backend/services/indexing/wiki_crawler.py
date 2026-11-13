"""MediaWiki API로 카테고리 순회 → 섹션 단위 청킹. yt-dlp 같은 스크래핑 없음."""
import re
import asyncio
import httpx

from core import observability as obs
from core.config import settings

API = "https://en.wikipedia.org/w/api.php"
MAX_CHUNK_CHARS = 3200  # ≈ 800 tokens


def _headers() -> dict:
    return {"User-Agent": settings.wiki_user_agent}


def _json(r: httpx.Response) -> dict:
    """MediaWiki 응답을 JSON 으로. 거부당하면 원인을 분명히 알려준다.

    UA 가 정책에 맞지 않으면 403 + text/plain 으로 돌아오는데, 그대로 `r.json()` 하면
    `JSONDecodeError: Expecting value` 만 남아 원인을 알 수 없다.
    """
    if r.status_code >= 400 or "json" not in r.headers.get("content-type", ""):
        raise RuntimeError(
            f"MediaWiki 요청 거부 (status={r.status_code}, "
            f"content-type={r.headers.get('content-type')}): {r.text[:200]} — "
            f"Wikimedia 로봇 정책(https://w.wiki/4wJS)은 연락처를 포함한 User-Agent 를 "
            f"요구한다. settings.wiki_user_agent 를 확인할 것.")
    return r.json()


async def category_members(client: httpx.AsyncClient, cat: str, depth: int = 2, seen=None) -> set[str]:
    seen = seen if seen is not None else set()
    titles, subcats, cont = set(), [], {}
    while True:
        r = await client.get(API, params={
            "action": "query", "list": "categorymembers", "cmtitle": cat,
            "cmlimit": 500, "cmtype": "page|subcat", "format": "json", **cont})
        data = _json(r)
        for m in data["query"]["categorymembers"]:
            if m["ns"] == 14:
                subcats.append(m["title"])
            else:
                titles.add(m["title"])
        if "continue" not in data:
            break
        cont = data["continue"]
    if depth > 1:
        for sc in subcats:
            if sc not in seen:
                seen.add(sc)
                titles |= await category_members(client, sc, depth - 1, seen)
    return titles


async def fetch_extract(client: httpx.AsyncClient, title: str) -> str | None:
    r = await client.get(API, params={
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
            for c in categories:
                titles |= await category_members(client, c, depth=2)
            found = len(titles)
            titles = sorted(titles)[:limit]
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
                      "avg_chunks_per_doc": round(chunks / len(docs), 1) if docs else 0})
        return docs
