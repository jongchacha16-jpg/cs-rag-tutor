"""벡터 + Postgres full-text 하이브리드, RRF 결합."""
import re

from sqlalchemy import text
from sqlalchemy.orm import Session
from core import observability as obs
from core.config import settings
from services.indexing.embedder import embed

VEC_SQL = text("""
SELECT c.id, c.section_path, c.content, d.title, d.url,
       1 - (c.embedding <=> CAST(:q AS vector)) AS score
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.subject = :subject
ORDER BY c.embedding <=> CAST(:q AS vector) LIMIT :k
""")
FTS_SQL = text("""
SELECT c.id, c.section_path, c.content, d.title, d.url,
       ts_rank(to_tsvector('english', c.content), to_tsquery('english', :q)) AS score
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.subject = :subject AND to_tsvector('english', c.content) @@ to_tsquery('english', :q)
ORDER BY score DESC LIMIT :k
""")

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


def search(db: Session, query: str, subject: str, k: int | None = None) -> list[dict]:
    k = k or settings.top_k
    # retriever 스팬을 현재 스팬으로 열어 두면 아래 embed() 가 자식으로 중첩된다.
    with obs.observe("hybrid.search", as_type="retriever",
                     input={"query": query, "subject": subject, "k": k}) as span:
        qv = embed([query], input_type="query")[0]
        vec = db.execute(VEC_SQL, {"q": str(qv), "subject": subject, "k": k * 2}).mappings().all()
        tsq = fts_query(query)
        fts = (db.execute(FTS_SQL, {"q": tsq, "subject": subject, "k": k * 2}).mappings().all()
               if tsq else [])

        fused: dict[int, dict] = {}
        for rank, row in enumerate(vec):
            fused.setdefault(row["id"], {**row, "rrf": 0.0, "sim": row["score"]})
            fused[row["id"]]["rrf"] += 1 / (60 + rank)
        for rank, row in enumerate(fts):
            fused.setdefault(row["id"], {**row, "rrf": 0.0, "sim": 0.0})
            fused[row["id"]]["rrf"] += 1 / (60 + rank)
        ranked = sorted(fused.values(), key=lambda r: r["rrf"], reverse=True)[:k]
        hits = [dict(r) for r in ranked]

        # 융합 '전' 후보를 각각 남긴다 — 어느 쪽이 기여했는지는 사후에 복원할 수 없다.
        # max_sim 과 min_similarity 의 관계가 chain.py 의 "유사도가 낮아…" 분기를 만든다.
        max_sim = max((h.get("sim") or 0) for h in hits) if hits else 0.0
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
                      "max_sim": round(max_sim, 4),
                      "min_similarity": settings.min_similarity,
                      "below_threshold": max_sim < settings.min_similarity,
                      "rrf_k": 60, "candidate_limit": k * 2})
        return hits
