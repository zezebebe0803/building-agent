# main.py
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from graph import run_agent, session_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="建筑规范 Agent API",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query:      str
    session_id: Optional[str] = "default"


class QueryResponse(BaseModel):
    answer:     str
    query:      str
    session_id: str
    turn:       int


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ask", response_model=QueryResponse)
async def ask(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query 不能为空")
    sid = req.session_id or "default"
    history_before = session_store.get(sid)
    turn = len([m for m in history_before if m["role"] == "user"]) + 1
    try:
        answer = await run_agent(req.query, session_id=sid)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return QueryResponse(answer=answer, query=req.query, session_id=sid, turn=turn)


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    session_store.clear(session_id)
    return {"message": f"session '{session_id}' 已清除"}


@app.get("/session/{session_id}/history")
async def get_history(session_id: str):
    history = session_store.history(session_id)
    return {
        "session_id": session_id,
        "turns":      len([m for m in history if m["role"] == "user"]),
        "messages":   history,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
