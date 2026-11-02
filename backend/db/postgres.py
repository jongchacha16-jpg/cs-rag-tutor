from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from core.config import settings

engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def init_db():
    from db import models  # noqa: F401 (모델 등록)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        # HNSW 인덱스 + full-text 인덱스 (하이브리드 검색)
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks "
            "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS chunks_fts ON chunks "
            "USING gin (to_tsvector('simple', content))"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
