"""벡터 + Postgres full-text 하이브리드, RRF 결합."""
import re

from sqlalchemy.orm import Session
from core import observability as obs
from core.config import settings
from db.repositories import ChunkRepository, FTS_SQL, VEC_SQL
from services.glossary import lookup as glossary
from services.indexing.embedder import embed

_LATIN = re.compile(r"[A-Za-z][A-Za-z0-9\-]{1,}")
_MAX_TERMS = 12


def fts_query(question: str) -> str:
    """질문에서 라틴 문자 용어만 뽑아 OR 로 묶는다. 뽑을 게 없으면 빈 문자열.

    왜 이렇게 하는가 (게이트 G6, 2026-11-13 실측):
    - `plainto_tsquery` 는 **모든 토큰을 AND** 로 묶는다. 한국어 질문이면
      `'위상' & '정렬' & 'topological' & 'sorting' & '은' & …` 이 되고, 한국어 토큰은
      영문 코퍼스에 없으므로 **AND 전체가 실패해 0건**이 된다.
    - 한국어뿐이 아니다. 영어 질문도 불용어까지 AND 되어 0건이었다. 즉 어휘 다리는
      사실상 모든 질문에서 기여한 적이 없고, RRF 가 한 다리로 돌고 있었다.
    - 어간·불용어는 `'english'` 설정이 처리하므로 여기서는 토큰만 고른다.

    라틴 용어가 없는 순수 한국어 질문(예: "해시 테이블의 충돌 해결 방법")은 영문
    코퍼스에서 어휘 검색이 원리적으로 불가능하다. 그때는 빈 문자열을 돌려 FTS 를
    건너뛰고 벡터 검색만 쓴다 — 결과를 조용히 비우는 대신 스팬에 이유를 남긴다.
    """
    terms = list(dict.fromkeys(m.group(0).lower() for m in _LATIN.finditer(question)))
    return " | ".join(terms[:_MAX_TERMS])


def _legs(db: Session, query: str, subject: str, k: int):
    """한 질의에 대한 (벡터 후보, 어휘 후보, tsquery)."""
    qv = embed([query], input_type="query")[0]
    vec = ChunkRepository.vector_search(db, qv, subject, k * 2)
    tsq = fts_query(query)
    fts = ChunkRepository.fts_search(db, tsq, subject, k * 2) if tsq else []
    return vec, fts, tsq


def search_with_meta(db: Session, query: str, subject: str, k: int | None = None) -> dict:
    """하이브리드 검색 결과와 함께 용어사전·유사도 메타데이터를 함께 반환한다."""
    k = k or settings.top_k
    # retriever 스팬을 현재 스팬으로 열어 두면 아래 embed() 가 자식으로 중첩된다.
    with obs.observe("hybrid.search", as_type="retriever",
                     input={"query": query, "subject": subject, "k": k}) as span:
        # 한국어 질의를 영문 용어로 잇는다. 확장 질의는 **원문을 대체하지 않고**
        # 별도 다리로 들어가 RRF 로 융합된다 — 실측 근거는 settings.glossary_expand
        # 주석 참조(치환은 원문의 정답 히트를 밀어내 서술형 순증이 0 이었다).
        res = glossary.resolve(db, query) if settings.glossary_expand else None
        expanded = glossary.expand(query, res.terms) if res and res.terms else None

        vec, fts, tsq = _legs(db, query, subject, k)
        if expanded:
            evec, efts, etsq = _legs(db, expanded, subject, k)
        else:
            evec, efts, etsq = [], [], ""

        # **질의별로 먼저 묶고, 그 결과를 동등하게 융합한다.** 네 다리를 한꺼번에
        # RRF 하면 안 된다 — 순수 한국어 원문은 라틴 용어가 없어 어휘 다리가 비어서
        # 다리 1개만 내는데 확장 질의는 2개를 내므로 **투표권이 2배**가 된다.
        # 실측(2026-11-13, 질의 45건) Recall@5: 4다리 일괄 0.822 / 질의별 선융합 0.867.
        # 차이는 전부 서술형에서 났다(13/19 → 15/19) — 원문이 맞힌 히트가 밀려나던 것이다.
        sims: dict[int, float] = {}
        for rows in (vec, evec):
            for row in rows:
                sims[row["id"]] = max(sims.get(row["id"], 0.0), row["score"])

        def fuse(*legs) -> list[dict]:
            acc: dict[int, dict] = {}
            for rows in legs:
                for rank, row in enumerate(rows):
                    cur = acc.setdefault(row["id"], {**row, "rrf": 0.0})
                    cur["rrf"] += 1 / (60 + rank)
            return sorted(acc.values(), key=lambda r: r["rrf"], reverse=True)

        per_query = [fuse(vec, fts)]
        if expanded:
            per_query.append(fuse(evec, efts))
        ranked = fuse(*[[{**r} for r in q] for q in per_query])[:k]
        # 유사도는 벡터 다리에서만 가져온다 — 어휘 다리의 ts_rank 는 유사도가 아니다.
        hits = [{**dict(r), "sim": sims.get(r["id"], 0.0)} for r in ranked]

        # 융합 '전' 후보를 각각 남긴다 — 어느 쪽이 기여했는지는 사후에 복원할 수 없다.
        # max_sim 과 min_similarity 의 관계가 chain.py 의 "유사도가 낮아…" 분기를 만든다.
        max_sim = max((h.get("sim") or 0) for h in hits) if hits else 0.0
        glossary_route = res.route if res else "disabled"
        glossary_terms = res.terms if res else []
        glossary_reason = res.reason if res else ""
        below_threshold = max_sim < settings.min_similarity

        obs.safe_update(
            span,
            output={"hit_ids": [h["id"] for h in hits],
                    "titles": [h["title"] for h in hits]},
            metadata={"vector_candidate_ids": [r["id"] for r in vec],
                      "fts_candidate_ids": [r["id"] for r in fts],
                      # 어휘 다리가 왜 비었는지 구분해 남긴다 (G6)
                      "fts_query": tsq,
                      "fts_skipped_no_latin": not tsq,
                      "vector_only": bool(len(vec) and not len(fts)),
                      # 용어사전 다리
                      "glossary_route": glossary_route,
                      "glossary_terms": glossary_terms,
                      "glossary_reason": glossary_reason,
                      "expanded_query": expanded,
                      "expanded_fts_query": etsq,
                      "expanded_vector_candidate_ids": [r["id"] for r in evec],
                      "expanded_fts_candidate_ids": [r["id"] for r in efts],
                      "max_sim": round(max_sim, 4),
                      "min_similarity": settings.min_similarity,
                      "below_threshold": below_threshold,
                      "rrf_k": 60, "candidate_limit": k * 2})
        return {
            "hits": hits,
            "max_sim": max_sim,
            "glossary_route": glossary_route,
            "glossary_terms": glossary_terms,
            "glossary_reason": glossary_reason,
            "expanded_query": expanded,
            "below_threshold": below_threshold,
        }


def search(db: Session, query: str, subject: str, k: int | None = None) -> list[dict]:
    return search_with_meta(db, query, subject, k=k)["hits"]
