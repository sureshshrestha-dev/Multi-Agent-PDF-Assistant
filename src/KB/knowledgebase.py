from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Callable, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session, sessionmaker

from core.db import get_db
from core.minio import delete_object, get_presigned_url, make_object_key, upload_bytes
from core.pgvector import get_vector_store
from core.user import UserDetail, get_current_user
from src.agents.pdf_parser import load_pdf_documents
from src.models.db_models import Conversation, UploadedFile

router = APIRouter(prefix="/files", tags=["Knowledge Base"])

logger = logging.getLogger(__name__)
MAX_PDF_BYTES = 10 * 1024 * 1024


def _timestamped_name(original_name: str) -> str:
    p = Path(original_name)
    if p.name.startswith(".") and not p.suffix:
        stem, suffix = "upload", p.name
    else:
        stem, suffix = p.stem or "upload", p.suffix or ".pdf"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return f"{stem}_{ts}{suffix}"


def _get_or_404(db: Session, user: UserDetail, file_name: str) -> UploadedFile:
    record = (
        db.query(UploadedFile)
        .filter_by(file_name=file_name, uploaded_by=user.user_id)
        .first()
    )
    if not record:
        raise HTTPException(404, f"File '{file_name}' not found.")
    return record


def _serialize_file(record: UploadedFile) -> dict:
    return {
        "id": record.id,
        "file_name": record.file_name,
        "original_name": record.original_name,
        "conversation_id": record.conversation_id,
        "status": record.status,
        "chunks_stored": record.chunks_stored,
        "error_message": record.error_message,
        "uploaded_at": record.uploaded_at,
    }


def _make_session_factory(db: Session) -> Callable[[], Session]:
    return sessionmaker(bind=db.get_bind(), autoflush=False, expire_on_commit=False)


def process_pdf_background(
    session_factory: Callable[[], Session],
    *,
    file_id: int,
    data: bytes,
    stored_name: str,
    original_name: str,
    current_user: UserDetail,
) -> None:
    """Parse, redact PII, chunk, and embed an uploaded PDF in the background."""
    with session_factory() as db:
        record = db.get(UploadedFile, file_id)
        if not record:
            return
        record.status = "processing"
        record.error_message = None
        db.commit()

    store = None
    embedded = False
    try:
        chunks = load_pdf_documents(data, stored_name)
        if not chunks:
            raise ValueError("No text found in PDF.")

        store = get_vector_store(current_user)
        store.add_documents(chunks, stored_name, original_name=original_name)
        embedded = True

        with session_factory() as db:
            record = db.get(UploadedFile, file_id)
            if not record:
                try:
                    store.delete_file(stored_name)
                except Exception:
                    pass
                return
            record.status = "ready"
            record.chunks_stored = len(chunks)
            record.error_message = None
            db.commit()
    except Exception as exc:
        logger.exception("Background PDF processing failed for %s", stored_name)
        if embedded and store is not None:
            try:
                store.delete_file(stored_name)
            except Exception:
                pass
        with session_factory() as db:
            record = db.get(UploadedFile, file_id)
            if record is not None:
                record.status = "failed"
                record.chunks_stored = 0
                record.error_message = str(exc)[:500]
                db.commit()


@router.post("/upload", status_code=202)
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    conversation_id: Annotated[Optional[str], Form()] = None,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv_id = conversation_id.strip() if conversation_id else None
    if conv_id:
        def _check_conv():
            return (
                db.query(Conversation)
                .filter_by(id=conv_id, user_id=current_user.user_id)
                .first()
            )

        if not await asyncio.to_thread(_check_conv):
            raise HTTPException(404, f"Conversation '{conv_id}' not found.")

    original_name = file.filename or "upload.pdf"
    stored_name = _timestamped_name(original_name)

    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file.")
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, "pdf upto only 10mb allowed")

    def _enqueue_record() -> UploadedFile:
        new_key = make_object_key(current_user.user_id, stored_name)
        upload_bytes(data, new_key)
        record = UploadedFile(
            file_name=stored_name,
            original_name=original_name,
            object_key=new_key,
            uploaded_by=current_user.user_id,
            conversation_id=conv_id,
            status="pending",
            chunks_stored=0,
            error_message=None,
        )
        try:
            db.add(record)
            db.commit()
            db.refresh(record)
        except Exception:
            db.rollback()
            try:
                delete_object(new_key)
            except Exception:
                pass
            raise
        return record

    record = await asyncio.to_thread(_enqueue_record)
    session_factory = _make_session_factory(db)
    background_tasks.add_task(
        process_pdf_background,
        session_factory,
        file_id=record.id,
        data=data,
        stored_name=stored_name,
        original_name=original_name,
        current_user=current_user,
    )
    return _serialize_file(record)


@router.get("")
async def list_files(
    conversation_id: Optional[str] = None,
    embedded_only: bool = False,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    def _query():
        q = db.query(UploadedFile).filter_by(uploaded_by=current_user.user_id)
        if conversation_id:
            q = q.filter_by(conversation_id=conversation_id)
        rows = q.order_by(UploadedFile.uploaded_at.desc()).all()
        if embedded_only:
            embedded_names = get_vector_store(current_user).list_embedded_files()
            rows = [r for r in rows if r.file_name in embedded_names]
        return rows

    rows = await asyncio.to_thread(_query)
    return {"files": [_serialize_file(r) for r in rows]}


@router.get("/{file_name}/status")
async def file_status(
    file_name: str,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = await asyncio.to_thread(_get_or_404, db, current_user, file_name)
    return _serialize_file(record)


@router.get("/{file_name}/download")
async def download_file(
    file_name: str,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = await asyncio.to_thread(_get_or_404, db, current_user, file_name)
    url = await asyncio.to_thread(get_presigned_url, record.object_key)
    return {
        "file_name": record.file_name,
        "original_name": record.original_name,
        "download_url": url,
    }


@router.delete("/{file_name}")
async def delete_file(
    file_name: str,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    def _delete() -> int:
        record = _get_or_404(db, current_user, file_name)
        chunks_deleted = get_vector_store(current_user).delete_file(file_name)
        delete_object(record.object_key)
        db.delete(record)
        db.commit()
        return chunks_deleted

    chunks_deleted = await asyncio.to_thread(_delete)
    return {"file_name": file_name, "chunks_deleted": chunks_deleted}
