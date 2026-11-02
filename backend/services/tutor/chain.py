"""RAG 튜터 체인: 하이브리드 검색 → 캐싱된 시스템 프롬프트 → SSE 스트리밍."""
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from core.llm import aclient, MODEL, cached_system
from core.config import settings
from db.models import ChatTurn, UserProfile
from services.retrieval.hybrid import search
from services.tutor.prompts import TUTOR_SYSTEM, LEVEL_STYLE
from services.indexing.subjects import SUBJECT_LABELS


def get_profile(db: Session, user_id: str) -> UserProfile:
    p = db.get(UserProfile, user_id)
    if not p:
        p = UserProfile(user_id=user_id)
        db.add(p); db.commit()
    if datetime.utcnow() - p.daily_reset > timedelta(days=1):
        p.daily_used, p.daily_reset = 0, datetime.utcnow(); db.commit()
    return p


def format_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[{i+1}] {h['title']} > {h['section_path']}\n{h['content']}"
                       for i, h in enumerate(hits))


async def stream_answer(db: Session, user_id: str, subject: str, question: str):
    p = get_profile(db, user_id)
    if p.tier == "free" and p.daily_used >= settings.free_daily_quota:
        yield {"event": "error", "data": "무료 일일 한도(5회) 초과"}
        return
    level = p.levels.get(subject, "beginner")
    hits = search(db, question, subject)
    if not hits or max(h.get("sim", 0) for h in hits) < settings.min_similarity:
        yield {"event": "notice", "data": "관련 자료의 유사도가 낮아 일반 지식 위주로 답합니다."}

    system = TUTOR_SYSTEM.format(level_style=LEVEL_STYLE[level], subject_label=SUBJECT_LABELS[subject])
    history = (db.query(ChatTurn).filter_by(user_id=user_id, subject=subject)
               .order_by(ChatTurn.id.desc()).limit(settings.history_turns).all())[::-1]
    messages = [{"role": t.role, "content": t.content} for t in history]
    messages.append({"role": "user", "content": f"[참고 자료]\n{format_context(hits)}\n\n[질문]\n{question}"})

    sources = [{"n": i + 1, "title": h["title"], "url": h["url"], "section": h["section_path"]}
               for i, h in enumerate(hits)]
    yield {"event": "sources", "data": sources}

    full = ""
    async with aclient.messages.stream(
        model=MODEL, system=cached_system(system), messages=messages,
        max_tokens=settings.paid_max_tokens if p.tier == "paid" else settings.free_max_tokens,
    ) as stream:
        async for delta in stream.text_stream:
            full += delta
            yield {"event": "token", "data": delta}
        usage = (await stream.get_final_message()).usage

    db.add(ChatTurn(user_id=user_id, subject=subject, role="user", content=question))
    db.add(ChatTurn(user_id=user_id, subject=subject, role="assistant", content=full, sources=sources))
    p.daily_used += 1
    db.commit()
    yield {"event": "done", "data": {"input_tokens": usage.input_tokens,
                                     "cache_read": getattr(usage, "cache_read_input_tokens", 0),
                                     "output_tokens": usage.output_tokens}}
