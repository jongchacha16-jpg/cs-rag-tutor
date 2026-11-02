import asyncio
from sqlalchemy.orm import Session
from db.postgres import SessionLocal, init_db
from db.models import Document, Chunk
from services.indexing.subjects import SUBJECTS
from services.indexing.wiki_crawler import crawl_subject
from services.indexing.embedder import embed


def load_docs(db: Session, docs: list[dict]) -> int:
    n = 0
    for d in docs:
        if db.query(Document).filter_by(title=d["title"]).first():
            continue
        doc = Document(title=d["title"], subject=d["subject"], url=d["url"])
        db.add(doc)
        db.flush()
        chunks = d["chunks"]
        if not chunks:
            continue
        vecs = embed([c["content"] for c in chunks])
        for c, v in zip(chunks, vecs):
            db.add(Chunk(document_id=doc.id, subject=d["subject"],
                         section_path=c["section_path"], content=c["content"], embedding=v))
            n += 1
        db.commit()
    return n


def main(subjects: list[str] | None = None, limit: int = 350):
    init_db()
    db = SessionLocal()
    for s in subjects or SUBJECTS:
        print(f"[{s}] crawling…")
        docs = asyncio.run(crawl_subject(s, SUBJECTS[s], limit))
        print(f"[{s}] {len(docs)} docs → embedding")
        n = load_docs(db, docs)
        print(f"[{s}] {n} chunks loaded")
    db.close()


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
