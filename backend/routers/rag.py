from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse
import json
from db.postgres import get_db
from db.models import ChatTurn
from services.indexing.subjects import SUBJECT_LABELS
from services.tutor import diagnose, curriculum
from services.tutor.chain import stream_answer, get_profile

router = APIRouter(prefix="/rag", tags=["rag"])


class StartReq(BaseModel):
    user_id: str
    subject: str

class SubmitReq(BaseModel):
    user_id: str
    choice: int

class CurriculumReq(BaseModel):
    user_id: str
    subject: str

class ChatReq(BaseModel):
    user_id: str
    subject: str
    question: str


@router.get("/subjects")
def subjects():
    return [{"key": k, "label": v} for k, v in SUBJECT_LABELS.items()]


@router.post("/diagnose")
def diagnose_start(req: StartReq):
    return diagnose.start(req.user_id, req.subject)


@router.post("/submit")
def diagnose_submit(req: SubmitReq, db: Session = Depends(get_db)):
    res = diagnose.submit(req.user_id, req.choice)
    if res.get("done"):
        p = get_profile(db, req.user_id)
        p.levels = {**p.levels, res["subject"]: res["level"]}
        db.commit()
    return res


@router.post("/curriculum")
def make_curriculum(req: CurriculumReq, db: Session = Depends(get_db)):
    p = get_profile(db, req.user_id)
    level = p.levels.get(req.subject, "beginner")
    weak = diagnose.SESSIONS.get(req.user_id, {}).get("weak", [])
    return curriculum.build(req.subject, level, weak)


@router.post("/chat")
async def chat(req: ChatReq, db: Session = Depends(get_db)):
    async def gen():
        async for ev in stream_answer(db, req.user_id, req.subject, req.question):
            yield {"event": ev["event"], "data": json.dumps(ev["data"], ensure_ascii=False)}
    return EventSourceResponse(gen())


@router.get("/history")
def history(user_id: str, subject: str, db: Session = Depends(get_db)):
    turns = db.query(ChatTurn).filter_by(user_id=user_id, subject=subject).order_by(ChatTurn.id).all()
    return [{"role": t.role, "content": t.content, "sources": t.sources} for t in turns]
