from contextlib import contextmanager

from sqlalchemy import create_engine, inspect, text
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
        conn.execute(text("ALTER TABLE user_profiles "
                          "ADD COLUMN IF NOT EXISTS profile_meta JSON DEFAULT '{}'::json"))
        # 전문검색 인덱스는 'english' 설정을 쓴다. 코퍼스가 영문 위키피디아이므로
        # 어간 추출(sorting→sort)과 불용어 제거(what/is/the)가 모두 이득이다.
        # 'simple' 은 둘 다 하지 않아 어휘 검색이 사실상 무력했다 (게이트 G6).
        # 이름을 바꿔 구 인덱스(simple)를 확실히 떨어내고 새로 만든다.
        conn.execute(text("DROP INDEX IF EXISTS chunks_fts"))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS chunks_fts_en ON chunks "
            "USING gin (to_tsvector('english', content))"))
    _verify_schema()


def _verify_schema() -> None:
    """ORM 이 선언한 컬럼이 실제 테이블에 다 있는지 확인하고, 없으면 멈춘다.

    `create_all()` 은 기존 테이블에 컬럼을 추가하지 않으므로 새 컬럼은 위 ALTER 로
    직접 넣어야 한다. 그 ALTER 를 빼먹으면 질의 도중 psycopg `UndefinedColumn` 으로
    터지는데, 스택이 SQLAlchemy 내부라 원인이 보이지 않고 테스트는 더미
    DATABASE_URL 을 쓰므로 초록으로 남는다 — 2026-11-27 에 `user_profiles.profile_meta`
    누락으로 평가 하네스가 **양쪽 엔진 모두** 즉사했고 테스트 117개는 통과했다.
    그래서 시작 시점에 컬럼 이름을 들고 멈춘다.

    컬럼을 자동 생성하지는 않는다. `embed_model`·`profile_meta` 처럼 서버 기본값
    (`DEFAULT ''`, `DEFAULT '{}'::json`)이 필요한 경우 ORM 의 파이썬쪽 `default=` 로는
    만들 수 없어 기존 행이 NULL 로 남는다. `_check_model()` 의 `SELECT DISTINCT
    embed_model` 이 그 NULL 을 조용히 통과시키므로, 자동 생성은 시끄러운 실패를
    조용한 실패로 바꾸는 거래가 된다. 기본값과 백필은 사람이 ALTER 에 적는다.
    """
    insp = inspect(engine)
    missing: list[str] = []
    for name, table in Base.metadata.tables.items():
        if not insp.has_table(name):
            continue                      # create_all 이 방금 만들었거나 만들 테이블
        actual = {c["name"] for c in insp.get_columns(name)}
        missing += [f"{name}.{c.name}" for c in table.columns if c.name not in actual]
    if missing:
        raise RuntimeError(
            "스키마가 ORM 과 어긋났다 — 실제 테이블에 없는 컬럼: "
            + ", ".join(sorted(missing))
            + "\ndb/postgres.py::init_db() 에 "
              "`ALTER TABLE <표> ADD COLUMN IF NOT EXISTS <컬럼> <타입> DEFAULT <기본값>` "
              "을 추가하라."
        )


@contextmanager
def session_scope():
    """스레드·워커별로 독립된 SQLAlchemy 세션을 제공하고 안전하게 닫는다.

    LangGraph 의 병렬 Send 워커나 복수 과목 서브그래프가 동시에 PostgreSQL 을
    조회할 때 단일 Session 을 공유하면 psycopg 예외가 나므로 반드시 이 컨텍스트로
    워커별 세션을 격리한다.
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
