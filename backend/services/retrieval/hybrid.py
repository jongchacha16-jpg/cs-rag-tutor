"""벡터 + Postgres full-text 하이브리드, RRF 결합."""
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
       ts_rank(to_tsvector('simple', c.content), plainto_tsquery('simple', :q)) AS score
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.subject = :subject AND to_tsvector('simple', c.content) @@ plainto_tsquery('simple', :q)
ORDER BY score DESC LIMIT :k
""")


def search(db: Session, query: str, subject: str, k: int | None = None) -> list[dict]:
    k = k or settings.top_k
    # retriever 스팬을 현재 스팬으로 열어 두면 아래 embed() 가 자식으로 중첩된다.
    with obs.observe("hybrid.search", as_type="retriever",
                     input={"query": query, "subject": subject, "k": k}) as span:
        qv = embed([query], input_type="query")[0]
        vec = db.execute(VEC_SQL, {"q": str(qv), "subject": subject, "k": k * 2}).mappings().all()
        fts = db.execute(FTS_SQL, {"q": query, "subject": subject, "k": k * 2}).mappings().all()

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
                      "vector_only": len(vec) and not len(fts),
                      "max_sim": round(max_sim, 4),
                      "min_similarity": settings.min_similarity,
                      "below_threshold": max_sim < settings.min_similarity,
                      "rrf_k": 60, "candidate_limit": k * 2})
        return hits
