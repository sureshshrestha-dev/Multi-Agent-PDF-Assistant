from __future__ import annotations

import asyncio
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Form, HTTPException
from langchain_core.messages import HumanMessage
from sqlalchemy.orm import Session

from core.db import get_db
from core.user import UserDetail, get_current_user
from src.agents.graph import graph
from src.chat.chat_history import (
    get_message_history,
    get_recent_messages,
    save_message,
)
from src.models.db_models import UploadedFile

router = APIRouter()


def _load_chat_context(
    db: Session, *, user_id: str, file_name: Optional[str]
) -> tuple[Optional[str], list[dict[str, str]], list]:
    """Fetch uploaded files list, validate optional target file, and load recent history."""
    files = (
        db.query(UploadedFile)
        .filter_by(uploaded_by=user_id)
        .order_by(UploadedFile.uploaded_at.desc())
        .all()
    )
    available_files = [
        {"file_name": f.file_name, "original_name": f.original_name} for f in files
    ]

    resolved_file: Optional[str] = None
    if file_name:
        target = file_name.strip()
        match = next(
            (f for f in files if f.file_name == target or f.original_name == target),
            None,
        )
        if not match:
            raise HTTPException(404, f"File '{target}' not found.")
        resolved_file = match.file_name

    past = get_recent_messages(db, user_id=user_id, limit=5)
    return resolved_file, available_files, past


@router.post("/chat")
async def chat(
    query: Annotated[str, Form()],
    file_name: Annotated[Optional[str], Form()] = None,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    user_query = query.strip()
    if not user_query:
        raise HTTPException(400, "Provide a message.")

    resolved_file, available_files, past = await asyncio.to_thread(
        _load_chat_context,
        db,
        user_id=current_user.user_id,
        file_name=file_name,
    )

    try:
        result = await graph.ainvoke(
            {
                "messages": [*past, HumanMessage(content=user_query)],
                "current_user": current_user,
                "file_name": resolved_file,
                "available_files": available_files,
            }
        )
    except Exception as exc:
        raise HTTPException(502, f"Assistant failed: {exc}") from exc

    ai_text = ""
    if result.get("messages"):
        last_msg = result["messages"][-1]
        ai_text = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    msg_row = await asyncio.to_thread(
        save_message,
        db,
        current_user=current_user,
        msg_query=user_query,
        ai_response=ai_text,
        agent_outputs=result.get("agent_outputs"),
    )

    return {
        "id": msg_row.id,
        "query": user_query,
        "response": ai_text,
    }


@router.get("/chat/history")
async def chat_history(
    limit: int = 20,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = await asyncio.to_thread(
        get_message_history, db, user_id=current_user.user_id, limit=limit
    )
    return {
        "messages": [
            {
                "id": r.id,
                "query": r.msg_query,
                "response": r.ai_response,
                "agent_outputs": r.agent_outputs or [],
                "created_at": r.created_at,
            }
            for r in rows
        ]
    }
