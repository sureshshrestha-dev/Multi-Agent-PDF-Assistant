import asyncio
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from core.db import engine, get_db, init_db
from core.minio import ensure_bucket
import src.models.db_models  # noqa: F401  (register ORM tables)

from src.KB.knowledgebase import router as kb_router
from src.auth.auth import router as auth_router
from src.chat.chat import router as chat_router


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(init_db)
    await asyncio.to_thread(ensure_bucket)
    yield
    await asyncio.to_thread(engine.dispose)


app = FastAPI(lifespan=lifespan, max_body_size=12 * 1024 * 1024)

app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(kb_router)


@app.get("/health")
async def health(db: Session = Depends(get_db)):
    try:
        await asyncio.to_thread(db.execute, text("SELECT 1"))
    except Exception:
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ok"}
