from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from core import observability as obs
from core.config import settings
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

# LangGraph 경로는 `RAG_ENGINE=langgraph` 일 때만 마운트한다.
#
# 이유 두 가지다.
# 1) `/agent/chat` 은 classic(`services/tutor/chain.py`)이 하는 일일 한도 검사와
#    `daily_used` 증가를 하지 않는다. 두 경로가 같은 사용자를 다르게 판단하는
#    상태를 공개해 두면 안 된다. (인증이 없어 한도 자체가 방어선은 아니지만,
#    경로끼리 동작이 어긋나는 것은 별개 문제다.)
# 2) 운영 경로로 쓸지는 30항목 A/B 결과를 보고 정한다. 그때까지 LangGraph 는
#    평가 대상이고, 평가는 `eval/run_eval.py --engine langgraph` 로 돈다 —
#    라우터가 떠 있을 필요가 없다.
#
# 이 스위치는 `--engine` 플래그와 **별개**다. 여기는 HTTP 노출 여부만 정한다.
#
# import 도 안쪽에 둔다. 모듈을 위에서 받아 두면 classic 으로 띄워도
# `services/agent/*` 와 `langgraph` 가 매번 import 되어, classic 전용 배포가
# `langgraph` 설치에 계속 묶인다. 스위치가 끄는 것은 노출만이 아니라 의존성이다.
if settings.rag_engine == "langgraph":
    from routers import agent

    app.include_router(agent.router)


@app.get("/health")
def health():
    return {"ok": True}
