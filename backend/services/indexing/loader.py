import asyncio
import time
from sqlalchemy.orm import Session
from core import observability as obs
from db.postgres import SessionLocal, init_db
from db.models import Document, Chunk
from services.glossary.concepts import CONCEPTS
from services.indexing.subjects import SUBJECTS
from services.indexing.wiki_crawler import crawl_subject, crawl_titles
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


def main(subjects: list[str] | None = None, limit: int = 350,
         source: str = "concepts"):
    """인덱싱. 과목당 스팬 1개 + 문서당 임베딩 스팬이 남는다.

    청크 단위 스팬은 만들지 않는다 — 청크는 1만~3만 개라 Langfuse Hobby 의
    월 50,000 units 를 그것만으로 소진한다 (계획서 D3).

    `source="concepts"`(기본) 는 손으로 고른 개념 시드 목록으로 직접 가져온다.
    `source="category"` 는 구 카테고리 순회 경로다 — 비교·재현용으로만 남겨
    두었다. 순회로 모은 코퍼스는 CS 교과 개념을 담지 못한다 (운영기록 참조).
    """
    init_db()
    db = SessionLocal()
    targets = list(subjects or SUBJECTS)
    with obs.observe("index.run", as_type="span",
                     input={"subjects": targets, "limit": limit, "source": source}) as run:
        totals = {}
        for s in targets:
            with obs.observe(f"index.{s}", as_type="span",
                             input={"subject": s, "source": source,
                                    "seeds": len(CONCEPTS[s]) if source == "concepts" else None,
                                    "categories": SUBJECTS[s] if source == "category" else None,
                                    "limit": limit}) as sp:
                t0 = time.perf_counter()
                print(f"[{s}] crawling ({source})…")
                if source == "concepts":
                    docs = asyncio.run(crawl_titles(s, CONCEPTS[s]))
                else:
                    docs = asyncio.run(crawl_subject(s, SUBJECTS[s], limit))
                crawled_at = time.perf_counter()
                print(f"[{s}] {len(docs)} docs → embedding")
                n = load_docs(db, docs)
                elapsed = time.perf_counter() - t0
                print(f"[{s}] {n} chunks loaded ({elapsed:.1f}s)")
                totals[s] = {"docs": len(docs), "chunks": n}
                obs.safe_update(sp, output={"docs": len(docs), "chunks": n},
                                metadata={"crawl_s": round(crawled_at - t0, 1),
                                          "embed_load_s": round(elapsed - (crawled_at - t0), 1),
                                          "elapsed_s": round(elapsed, 1)})
        obs.safe_update(run, output=totals,
                        metadata={"total_docs": sum(v["docs"] for v in totals.values()),
                                  "total_chunks": sum(v["chunks"] for v in totals.values())})
    db.close()
    obs.shutdown()   # 스크립트이므로 종료 전에 전송을 보장한다


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
