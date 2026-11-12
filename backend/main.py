from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from core import observability as obs
from db.postgres import init_db
from routers import rag


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield
    # 전송 대기 중인 트레이스를 종료 시 밀어낸다 (없으면 마지막 요청들이 유실된다)
    obs.shutdown()


app = FastAPI(title="CS Tutor MVP", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(rag.router)


@app.get("/health")
def health():
    return {"ok": True}
