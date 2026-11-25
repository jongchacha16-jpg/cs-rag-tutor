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
        # `create_all()` 은 **기존 테이블에 컬럼을 추가하지 않는다.** 이 프로젝트에
        # 마이그레이션 도구가 없어서 같은 문제를 playlist-bot 의 `videos.error` 에서
        # 이미 겪었고, 2026-11-20 에는 구 코드가 테이블을 먼저 깔아 `concepts` 자체가
        # 생기지 않았다. 새 컬럼은 여기서 명시적으로 추가한다.
        conn.execute(text("ALTER TABLE concepts "
                          "ADD COLUMN IF NOT EXISTS embed_model VARCHAR(100) DEFAULT ''"))
        # 전문검색 인덱스는 'english' 설정을 쓴다. 코퍼스가 영문 위키피디아이므로
        # 어간 추출(sorting→sort)과 불용어 제거(what/is/the)가 모두 이득이다.
        # 'simple' 은 둘 다 하지 않아 어휘 검색이 사실상 무력했다 (게이트 G6).
        # 이름을 바꿔 구 인덱스(simple)를 확실히 떨어내고 새로 만든다.
        conn.execute(text("DROP INDEX IF EXISTS chunks_fts"))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS chunks_fts_en ON chunks "
            "USING gin (to_tsvector('english', content))"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
