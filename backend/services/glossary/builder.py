"""용어사전 구축: 영문 정규 제목 → ko 제목 + 별칭 + 도입부 카드 → 임베딩 → DB.

비용: langlinks/extracts/redirects 는 전부 **무료 공개 API** 다. 유료는 카드
임베딩뿐이고 206개 개념이 약 3만 토큰 = $0.0006 (text-embedding-3-small).

품질 게이트가 두 개인 이유 (2026-11-13 실측). 둘은 서로 다른 것을 잡는다:

G-A 왕복 검사 (en → ko → en): 시드 제목이 틀렸거나 개명된 것을 잡는다.
    잡은 예: `Paging → 메모리 페이징 → Memory paging` (리다이렉트 개명, 무해)
G-B 본문 검사 (도입부 길이): 동음이의/빈 문서를 잡는다.
    잡은 예: `Deadlock → 데드락 (동음이의)` — 도입부가 비어 카드가 12자였다.
    **이건 왕복 검사를 통과한다** (ko 동음이의 페이지가 en `Deadlock` 으로 되돌아옴).
    그래서 왕복만으로는 부족하고, 거꾸로 개명은 본문 검사를 통과한다.
한 가지 더: `prop=pageprops&ppprop=disambiguation` 은 이 케이스에서 **발동하지
않았다**(ko 동음이의 페이지에 플래그가 없음). 그래서 플래그 대신 본문 길이를 쓴다.
"""
import time

import httpx
from sqlalchemy import text as sql
from sqlalchemy.orm import Session

from core import observability as obs
from core.config import settings
from db.models import Concept
from services.glossary.concepts import ALL, subject_of
from services.indexing.embedder import embed

EN_API = "https://en.wikipedia.org/w/api.php"
KO_API = "https://ko.wikipedia.org/w/api.php"
_TITLES_PER_CALL = 50      # langlinks/redirects 상한
_EXTRACTS_PER_CALL = 20    # prop=extracts 는 exlimit 20 이 상한
_MIN_CARD_CHARS = 120      # G-B: 이보다 짧으면 동음이의/빈 문서로 본다
_MAX_INTRO_CHARS = 600


def _headers() -> dict:
    return {"User-Agent": settings.wiki_user_agent}


def _batches(xs: list, n: int):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _resolve(client: httpx.Client, api: str, params: dict, titles: list[str]) -> dict:
    """titles 를 넣고 normalized/redirects 를 거쳐 제목별 page 를 돌려준다.

    MediaWiki 는 제목을 정규화하고 리다이렉트를 따라가면서 **응답 키를 바꿔 버린다**.
    요청한 제목으로 되찾으려면 그 매핑을 직접 되짚어야 한다.
    """
    r = client.get(api, params={**params, "action": "query", "format": "json",
                               "redirects": 1, "titles": "|".join(titles)})
    r.raise_for_status()
    q = r.json()["query"]
    norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
    rdr = {x["from"]: x["to"] for x in q.get("redirects", [])}
    by_title = {p["title"]: p for p in q["pages"].values()}
    out = {}
    for t in titles:
        k = norm.get(t, t)
        k = rdr.get(k, k)
        out[t] = by_title.get(k) or {}
    time.sleep(settings.wiki_min_interval)
    return out


def _langlink(client: httpx.Client, api: str, titles: list[str],
              lang: str) -> dict[str, tuple[str, str | None]]:
    """요청 제목 → (정규 제목, 해당 언어 제목).

    **정규 제목을 같이 돌려주는 것이 중요하다.** 시드 제목이 리다이렉트인 경우가
    흔하고(`Deque` → `Double-ended queue`, `OLAP` → `Online analytical processing`),
    그걸 모르면 왕복 검사가 전부 오탐이 된다. 실측: 왕복 불일치 11건 중 10건이
    단순 개명이었고 ko 매핑은 옳았다.
    """
    out: dict[str, tuple[str, str | None]] = {}
    for b in _batches(titles, _TITLES_PER_CALL):
        for t, p in _resolve(client, api, {"prop": "langlinks", "lllang": lang,
                                           "lllimit": 500}, b).items():
            ll = p.get("langlinks")
            out[t] = (p.get("title") or t, ll[0]["*"] if ll else None)
    return out


def build_cards(en_titles: list[str]) -> list[dict]:
    """영문 제목 목록 → 카드 목록. 유료 호출 없음."""
    with obs.observe("glossary.fetch", as_type="tool",
                     input={"concepts": len(en_titles)}) as span:
        t0 = time.perf_counter()
        with httpx.Client(headers=_headers(), timeout=30) as c:
            resolved = _langlink(c, EN_API, en_titles, "ko")
            canon = {t: v[0] for t, v in resolved.items()}
            ko_of = {t: v[1] for t, v in resolved.items()}
            kos = sorted({k for k in ko_of.values() if k})

            intro: dict[str, str] = {}
            for b in _batches(kos, _EXTRACTS_PER_CALL):
                for t, p in _resolve(c, KO_API, {"prop": "extracts", "exintro": 1,
                                                 "explaintext": 1,
                                                 "exlimit": _EXTRACTS_PER_CALL}, b).items():
                    intro[t] = (p.get("extract") or "").strip().replace("\n", " ")

            alias: dict[str, list[str]] = {}
            for b in _batches(kos, _TITLES_PER_CALL):
                for t, p in _resolve(c, KO_API, {"prop": "redirects",
                                                 "rdlimit": 500}, b).items():
                    alias[t] = [x["title"] for x in p.get("redirects", [])]

            # G-A 왕복: ko → en 이 **정규** 제목으로 되돌아오는가
            back = {t: v[1] for t, v in _langlink(c, KO_API, kos, "en").items()}

        cards = []
        seen_canon: dict[str, str] = {}
        for en in en_titles:
            cn = canon.get(en, en)
            ko = ko_of.get(en)
            if not ko:
                cards.append({"en": cn, "ko": "", "aliases": [], "card": "",
                              "status": "no_ko", "note": "ko langlink 없음"})
                continue
            # G-C 중복: 서로 다른 시드가 같은 문서로 리다이렉트되는 경우.
            # 실측: `Three-way handshake` 는 ko 에 독립 문서가 없어 전송 제어
            # 프로토콜로 흡수된다 → TCP 와 같은 개념이 두 번 들어온다.
            if cn in seen_canon:
                cards.append({"en": cn, "ko": ko, "aliases": [], "card": "",
                              "status": "duplicate",
                              "note": f"'{seen_canon[cn]}' 와 같은 문서로 해석됨"})
                continue
            seen_canon[cn] = en
            al = alias.get(ko, [])
            body = (intro.get(ko) or "")[:_MAX_INTRO_CHARS]
            head = ko + (f" ({', '.join(al[:6])})" if al else "")
            card = f"{head}. {body}".strip()
            rt = back.get(ko)
            status, note = "ok", ""
            if len(card) < _MIN_CARD_CHARS:                       # G-B
                status, note = "thin", f"카드 {len(card)}자 — 동음이의/빈 문서 의심"
            elif (rt or "").lower() != cn.lower():                # G-A
                status, note = "roundtrip", f"왕복 불일치: {cn} → {ko} → {rt}"
            cards.append({"en": cn, "ko": ko, "aliases": al, "card": card,
                          "status": status, "note": note,
                          "seed": en if en != cn else ""})

        bad = [c for c in cards if c["status"] != "ok"]
        obs.safe_update(
            span,
            output={"cards": len(cards), "ok": len(cards) - len(bad)},
            metadata={"elapsed_s": round(time.perf_counter() - t0, 2),
                      # 게이트에 걸린 항목은 수치만 남기지 않고 제목까지 남긴다 —
                      # 시드 목록을 고치는 게 유일한 해결책이므로 무엇인지 알아야 한다
                      "failed": [{"en": c["en"], "status": c["status"], "note": c["note"]}
                                 for c in bad],
                      "avg_card_chars": round(sum(len(c["card"]) for c in cards) / max(len(cards), 1))})
        return cards


def build(db: Session, en_titles: list[str] | None = None, replace: bool = True) -> dict:
    en_titles = en_titles or ALL
    with obs.observe("glossary.build", as_type="chain",
                     input={"concepts": len(en_titles), "replace": replace}) as span:
        t0 = time.perf_counter()
        cards = build_cards(en_titles)
        usable = [c for c in cards if c["status"] == "ok"]
        # 걸러진 카드는 임베딩하지 않는다 — 빈 본문을 임베딩하면 의미 없는 벡터가
        # 후보 집합에 들어가 네거티브 질의를 끌어당긴다.
        # 용어사전 전용 모델을 쓴다 — 코퍼스와 다르다 (settings 주석 참조).
        model = settings.glossary_embed_model
        vecs = embed([c["card"] for c in usable], input_type="document",
                     model=model) if usable else []

        # 삭제는 **임베딩이 성공한 뒤에** 한다. 먼저 지우면 임베딩이 실패할 때
        # 용어사전이 빈 상태로 남고, lookup 은 모든 질의를 조용히 기각한다.
        if replace:
            db.execute(sql("DELETE FROM concepts"))
        for c, v in zip(usable, vecs):
            # 과목은 시드 제목으로 찾는다 — 정규화로 제목이 바뀌면 시드 목록의
            # 키와 달라지므로 cn 으로는 못 찾는다.
            subj = subject_of(c.get("seed") or c["en"]) or subject_of(c["en"]) or ""
            db.add(Concept(en_title=c["en"], ko_title=c["ko"], subject=subj,
                           aliases=c["aliases"], card=c["card"], embedding=v,
                           status="ok", note="", embed_model=model))
        db.commit()
        stats = {"total": len(cards), "stored": len(usable),
                 "skipped": len(cards) - len(usable), "embed_model": model,
                 "elapsed_s": round(time.perf_counter() - t0, 2)}
        obs.safe_update(span, output=stats)
        return stats
