"""벡터 + Postgres full-text 하이브리드, RRF 결합."""
from sqlalchemy import text
from sqlalchemy.orm import Session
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
    return [dict(r) for r in ranked]
