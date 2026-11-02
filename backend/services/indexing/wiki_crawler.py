"""MediaWiki API로 카테고리 순회 → 섹션 단위 청킹. yt-dlp 같은 스크래핑 없음."""
import re
import asyncio
import httpx

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "cs-tutor-mvp/0.1 (student project)"}
MAX_CHUNK_CHARS = 3200  # ≈ 800 tokens


async def category_members(client: httpx.AsyncClient, cat: str, depth: int = 2, seen=None) -> set[str]:
    seen = seen if seen is not None else set()
    titles, subcats, cont = set(), [], {}
    while True:
        r = await client.get(API, params={
            "action": "query", "list": "categorymembers", "cmtitle": cat,
            "cmlimit": 500, "cmtype": "page|subcat", "format": "json", **cont})
        data = r.json()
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
    pages = r.json()["query"]["pages"]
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
    async with httpx.AsyncClient(headers=HEADERS, timeout=30) as client:
        titles = set()
        for c in categories:
            titles |= await category_members(client, c, depth=2)
        titles = sorted(titles)[:limit]
        sem = asyncio.Semaphore(8)
        async def one(t):
            async with sem:
                ext = await fetch_extract(client, t)
                if not ext:
                    return None
                return {"title": t, "subject": subject,
                        "url": f"https://en.wikipedia.org/wiki/{t.replace(' ', '_')}",
                        "chunks": chunk_by_section(t, ext)}
        docs = await asyncio.gather(*[one(t) for t in titles])
        return [d for d in docs if d]
