from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from core.db import get_db
from core.minio import delete_object, get_presigned_url, make_object_key, upload_bytes
from core.pgvector import get_vector_store
from core.user import UserDetail, get_current_user
from src.agents.pdf_parser import load_pdf_documents
from src.models.db_models import Conversation, UploadedFile, User

router = APIRouter(prefix="/files", tags=["Knowledge Base"])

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


@router.post("/upload")
async def upload_file(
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
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, "pdf upto only 10mb allowed")

    try:
        chunks = await asyncio.to_thread(load_pdf_documents, data, stored_name)
    except Exception:
        raise HTTPException(400, "Failed to read PDF.")
    if not chunks:
        raise HTTPException(400, "No text found in PDF.")

    def _save_to_storage_and_db() -> None:
        db.merge(User(**current_user.model_dump()))
        new_key = make_object_key(current_user.user_id, stored_name)

        upload_bytes(data, new_key)
        store = None
        embedded = False
        try:
            store = get_vector_store(current_user)
            store.add_documents(chunks, stored_name, original_name=original_name)
            embedded = True

            db.add(
                UploadedFile(
                    file_name=stored_name,
                    original_name=original_name,
                    object_key=new_key,
                    uploaded_by=current_user.user_id,
                    conversation_id=conv_id,
                )
            )
            db.commit()
        except Exception:
            db.rollback()
            if embedded and store is not None:
                try:
                    store.delete_file(stored_name)
                except Exception:
                    pass
            try:
                delete_object(new_key)
            except Exception:
                pass
            raise

    await asyncio.to_thread(_save_to_storage_and_db)
    return {
        "file_name": stored_name,
        "original_name": original_name,
        "conversation_id": conv_id,
        "chunks_stored": len(chunks),
    }


@router.get("")
async def list_files(
    conversation_id: Optional[str] = None,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    def _query():
        q = db.query(UploadedFile).filter_by(uploaded_by=current_user.user_id)
        if conversation_id:
            q = q.filter_by(conversation_id=conversation_id)
        return q.order_by(UploadedFile.uploaded_at.desc()).all()

    rows = await asyncio.to_thread(_query)
    return {
        "files": [
            {
                "id": r.id,
                "file_name": r.file_name,
                "original_name": r.original_name,
                "conversation_id": r.conversation_id,
                "uploaded_at": r.uploaded_at,
            }
            for r in rows
        ]
    }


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
