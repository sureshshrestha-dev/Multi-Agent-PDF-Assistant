from contextlib import asynccontextmanager
from typing import Annotated, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from sqlalchemy import text
from sqlalchemy.orm import Session

from core.db import engine, get_db, init_db
from core.pgvector import get_vector_store
from core.user import UserDetail, get_current_user
from src.agents.pdf_parser import load_pdf_documents

# Import DB models so Base.metadata.create_all picks them up
import src.models.db_models  # noqa: F401

MAX_PDF_BYTES = 10 * 1024 * 1024
BODY_OVERHEAD = 1 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield
    engine.dispose()


app = FastAPI(lifespan=lifespan, max_body_size=1 * 1024 * 1024)

# Register chat router
from src.chat.chat import router as chat_router  # noqa: E402

app.include_router(chat_router)


@app.get("/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ok"}


# @app.post("/chat",
#     max_body_size=MAX_PDF_BYTES + BODY_OVERHEAD,
#     form_limits={"max_files": 1, "max_fields": 5, "max_part_size": 64 * 1024},
# )
# def chat(
#     query: Annotated[Optional[str], Form()] = None,
#     file: Annotated[Optional[UploadFile], File()] = None,
#     current_user: UserDetail = Depends(get_current_user),
# ):
#     if not query and not file:
#         raise HTTPException(400, "file or query is missing")
#
#     chunks_stored = 0
#     if file:
#         file_name = file.filename or "upload.pdf"
#         try:
#             chunks = load_pdf_documents(file.file.read(), file_name)
#         except Exception:
#             raise HTTPException(400, "fail to read PDF.")
#         if not chunks:
#             raise HTTPException(400, "No text found in PDF.")
#
#         store = get_vector_store(current_user)
#         store.delete_file(file_name)
#         store.add_documents(chunks, file_name)
#         chunks_stored = len(chunks)
#
#     return {
#         "query": query,
#         "filename": file.filename if file else None,
#         "chunks_stored": chunks_stored
#     }


@app.delete("/files/{file_name}")
def delete_file(
    file_name: str,
    current_user: UserDetail = Depends(get_current_user),
):
    if not file_name.strip():
        raise HTTPException(400, "Provide a file name.")

    store = get_vector_store(current_user)
    chunks_deleted = store.delete_file(file_name)
    if chunks_deleted == 0:
        raise HTTPException(404, f"File '{file_name}' not found.")

    return {
        "filename": file_name,
        "chunks_deleted": chunks_deleted,
        "user": current_user.username,
    }

