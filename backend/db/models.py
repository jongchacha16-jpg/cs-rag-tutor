from datetime import datetime
from sqlalchemy import String, Text, Integer, Float, DateTime, ForeignKey, JSON
from sqlalchemy.orm import Mapped, mapped_column
from pgvector.sqlalchemy import Vector
from db.postgres import Base

EMBED_DIM = 1024  # voyage-3 / bge-m3 모두 1024


class Document(Base):
    __tablename__ = "documents"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(300), unique=True)
    subject: Mapped[str] = mapped_column(String(50), index=True)
    url: Mapped[str] = mapped_column(String(500))


class Chunk(Base):
    __tablename__ = "chunks"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id"), index=True)
    subject: Mapped[str] = mapped_column(String(50), index=True)
    section_path: Mapped[str] = mapped_column(String(500))
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBED_DIM))


class UserProfile(Base):
    __tablename__ = "user_profiles"
    user_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    tier: Mapped[str] = mapped_column(String(20), default="free")
    levels: Mapped[dict] = mapped_column(JSON, default=dict)  # {subject: level}
    profile_meta: Mapped[dict] = mapped_column(JSON, default=dict)  # 7단계 진단 결과 + remember_profile
    daily_used: Mapped[int] = mapped_column(Integer, default=0)
    daily_reset: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ChatTurn(Base):
    __tablename__ = "chat_turns"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[str] = mapped_column(String(100), index=True)
    subject: Mapped[str] = mapped_column(String(50))
    role: Mapped[str] = mapped_column(String(10))
    content: Mapped[str] = mapped_column(Text)
    sources: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Concept(Base):
    """CS 개념 용어사전. 한국어 질의를 영문 정규 제목으로 잇는 다리.

    왜 필요한가 (2026-11-13 실측): 코퍼스가 영문이므로 순수 한국어 질의는
    - 어휘 검색: 라틴 토큰이 없어 FTS 가 원리적으로 0건 (hybrid.fts_query 참조)
    - 벡터 검색: text-embedding-3-small 로 한국어 질의 vs 영문 문서가 0.272~0.355
      (오답), 같은 질문을 영어로 하면 0.530~0.762 (정답)
    즉 질의를 영문 용어로 바꿔 주기만 하면 두 다리가 동시에 살아난다.

    `card` 는 임베딩 대상 텍스트다. 제목만으로는 서술형 질의("피벗으로 분할하고
    재귀 호출하는 정렬")가 걸릴 의미 표면이 없어서 별칭과 도입부를 합친다.
    실측 F1: 제목만 0.542 → 제목+별칭+도입부 0.667.
    """
    __tablename__ = "concepts"
    id: Mapped[int] = mapped_column(primary_key=True)
    en_title: Mapped[str] = mapped_column(String(300), unique=True)
    ko_title: Mapped[str] = mapped_column(String(300), index=True)
    subject: Mapped[str] = mapped_column(String(50), index=True)
    # ko 위키 넘겨주기 목록. 사용자가 치는 변형("퀵정렬","퀵소트","빠른 정렬")이
    # 여기 들어오므로 정확일치 경로의 재현율을 이 필드가 결정한다.
    aliases: Mapped[list] = mapped_column(JSON, default=list)
    card: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBED_DIM))
    # 품질 게이트 결과. ok 가 아닌 항목은 조회에서 제외하되 지우지는 않는다 —
    # 왜 빠졌는지 추적할 수 있어야 시드 목록을 고칠 수 있다.
    status: Mapped[str] = mapped_column(String(20), default="ok", index=True)
    note: Mapped[str] = mapped_column(String(500), default="")
    # 이 벡터를 만든 임베딩 모델. **질의도 같은 모델로 임베딩해야 한다.**
    # 다르면 점수가 조용히 무의미해지므로 lookup 이 불일치를 보면 바로 멈춘다.
    embed_model: Mapped[str] = mapped_column(String(100), default="")
