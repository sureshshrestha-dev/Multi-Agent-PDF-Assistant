from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Callable, Optional

from fastapi import APIRouter, Body, Depends, Form, HTTPException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel
from sqlalchemy.orm import Session, sessionmaker

from core.db import get_db
from core.user import UserDetail, get_current_user
from src.agents.graph import graph
from src.chat.chat_history import (
    create_conversation,
    delete_conversation,
    get_conversation,
    get_message_history,
    get_recent_messages,
    list_conversations,
    save_message,
    update_ai_response,
)
from src.models.db_models import Conversation, Message, UploadedFile

router = APIRouter()
logger = logging.getLogger(__name__)
_BACKGROUND_CHAT_TASKS: set[asyncio.Task] = set()


class CreateConversationRequest(BaseModel):
    title: Optional[str] = None


def _serialize_conversation(conv: Conversation) -> dict:
    return {
        "id": conv.id,
        "title": conv.title,
        "created_at": conv.created_at,
        "updated_at": conv.updated_at,
    }


def _serialize_message(m: Message) -> dict:
    return {
        "id": m.id,
        "conversation_id": m.conversation_id,
        "query": m.msg_query,
        "response": m.ai_response,
        "agent_outputs": m.agent_outputs or [],
        "tool_calls": m.tool_calls or [],
        "steps": [
            {
                "id": s.id,
                "role": s.role,
                "name": s.name,
                "agent": s.agent,
                "input": s.input_data,
                "output": s.output_data,
                "created_at": s.created_at,
            }
            for s in m.steps
        ],
        "created_at": m.created_at,
    }


def _load_chat_context(
    db: Session,
    *,
    user_id: str,
    conversation_id: Optional[str],
    file_name: Optional[str],
) -> tuple[Optional[str], Optional[str], list[dict[str, str]], list]:
    """Validate conversation/file scope and load conversation-scoped history."""
    resolved_conv_id: Optional[str] = None
    if conversation_id:
        conv_id = conversation_id.strip()
        conv = get_conversation(db, user_id=user_id, conversation_id=conv_id)
        if not conv:
            raise HTTPException(404, f"Conversation '{conv_id}' not found.")
        resolved_conv_id = conv.id

    files = (
        db.query(UploadedFile)
        .filter_by(uploaded_by=user_id)
        .order_by(UploadedFile.uploaded_at.desc())
        .all()
    )
    available_files = [
        {"file_name": f.file_name, "original_name": f.original_name}
        for f in files
        if f.status == "ready"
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
        if match.status in ("pending", "processing"):
            raise HTTPException(
                409,
                f"File '{target}' is still processing; please wait until it is ready.",
            )
        if match.status == "failed":
            detail = match.error_message or "unknown error"
            raise HTTPException(400, f"File '{target}' failed processing: {detail}")
        resolved_file = match.file_name

    past = (
        get_recent_messages(
            db, user_id=user_id, conversation_id=resolved_conv_id, limit=5
        )
        if resolved_conv_id
        else []
    )
    return resolved_conv_id, resolved_file, available_files, past


@router.post("/conversations", status_code=201)
async def create_conversation_route(
    payload: Optional[CreateConversationRequest] = Body(default=None),
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = await asyncio.to_thread(
        create_conversation,
        db,
        current_user=current_user,
        title=payload.title if payload else None,
    )
    return _serialize_conversation(conv)


@router.get("/conversations")
async def list_conversations_route(
    limit: int = 50,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = await asyncio.to_thread(
        list_conversations, db, user_id=current_user.user_id, limit=limit
    )
    return {"conversations": [_serialize_conversation(c) for c in rows]}


@router.get("/conversations/{conversation_id}/messages")
async def conversation_messages_route(
    conversation_id: str,
    limit: int = 50,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    def _fetch():
        conv = get_conversation(
            db, user_id=current_user.user_id, conversation_id=conversation_id
        )
        if not conv:
            raise HTTPException(404, f"Conversation '{conversation_id}' not found.")
        msgs = get_message_history(
            db, user_id=current_user.user_id, conversation_id=conversation_id, limit=limit
        )
        return conv, msgs

    conv, rows = await asyncio.to_thread(_fetch)
    return {
        "conversation": _serialize_conversation(conv),
        "messages": [_serialize_message(r) for r in rows],
    }


@router.delete("/conversations/{conversation_id}")
async def delete_conversation_route(
    conversation_id: str,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    deleted = await asyncio.to_thread(
        delete_conversation,
        db,
        user_id=current_user.user_id,
        conversation_id=conversation_id,
    )
    if not deleted:
        raise HTTPException(404, f"Conversation '{conversation_id}' not found.")
    return {"deleted": True, "conversation_id": conversation_id}


@router.post("/chat")
async def chat(
    query: Annotated[str, Form()],
    conversation_id: Annotated[Optional[str], Form()] = None,
    file_name: Annotated[Optional[str], Form()] = None,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    user_query = query.strip()
    if not user_query:
        raise HTTPException(400, "Provide a message.")

    resolved_conv_id, resolved_file, available_files, past = await asyncio.to_thread(
        _load_chat_context,
        db,
        user_id=current_user.user_id,
        conversation_id=conversation_id,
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

    def _persist() -> Message:
        conv_id = resolved_conv_id
        if not conv_id:
            conv = create_conversation(
                db, current_user=current_user, title=user_query[:80]
            )
            conv_id = conv.id
        return save_message(
            db,
            current_user=current_user,
            conversation_id=conv_id,
            msg_query=user_query,
            ai_response=ai_text,
            agent_outputs=result.get("agent_outputs"),
            tool_calls=result.get("tool_calls"),
            steps=result.get("steps"),
        )

    msg_row = await asyncio.to_thread(_persist)

    return _serialize_message(msg_row)


async def _run_chat_background(
    session_factory: Callable[[], Session],
    *,
    message_id: int,
    payload: dict,
) -> None:
    """Execute the multi-agent graph in the background and persist the final reply."""
    try:
        result = await graph.ainvoke(payload)
        ai_text = ""
        if result.get("messages"):
            last_msg = result["messages"][-1]
            ai_text = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
        ai_text = ai_text or "No response generated."

        def _save_ok() -> None:
            with session_factory() as db:
                update_ai_response(
                    db,
                    message_id,
                    ai_text,
                    agent_outputs=result.get("agent_outputs"),
                    tool_calls=result.get("tool_calls"),
                    steps=result.get("steps"),
                )

        await asyncio.to_thread(_save_ok)
    except Exception as exc:
        logger.exception("Background chat failed for message_id=%s", message_id)

        def _save_err() -> None:
            with session_factory() as db:
                update_ai_response(db, message_id, f"Assistant failed: {exc}")

        await asyncio.to_thread(_save_err)


@router.post("/chat/async", status_code=202)
async def chat_async(
    query: Annotated[str, Form()],
    conversation_id: Annotated[Optional[str], Form()] = None,
    file_name: Annotated[Optional[str], Form()] = None,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    user_query = query.strip()
    if not user_query:
        raise HTTPException(400, "Provide a message.")

    resolved_conv_id, resolved_file, available_files, past = await asyncio.to_thread(
        _load_chat_context,
        db,
        user_id=current_user.user_id,
        conversation_id=conversation_id,
        file_name=file_name,
    )

    def _create_pending() -> Message:
        conv_id = resolved_conv_id
        if not conv_id:
            conv = create_conversation(
                db, current_user=current_user, title=user_query[:80]
            )
            conv_id = conv.id
        return save_message(
            db,
            current_user=current_user,
            conversation_id=conv_id,
            msg_query=user_query,
            ai_response="",
        )

    msg_row = await asyncio.to_thread(_create_pending)
    session_factory = sessionmaker(
        bind=db.get_bind(), autoflush=False, expire_on_commit=False
    )
    payload = {
        "messages": [*past, HumanMessage(content=user_query)],
        "current_user": current_user,
        "file_name": resolved_file,
        "available_files": available_files,
    }
    task = asyncio.create_task(
        _run_chat_background(
            session_factory,
            message_id=msg_row.id,
            payload=payload,
        )
    )
    _BACKGROUND_CHAT_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_CHAT_TASKS.discard)

    return {
        "id": msg_row.id,
        "conversation_id": msg_row.conversation_id,
        "query": msg_row.msg_query,
        "status": "pending",
    }


@router.get("/chat/history")
async def chat_history(
    conversation_id: Optional[str] = None,
    limit: int = 20,
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    def _fetch():
        if conversation_id:
            conv = get_conversation(
                db, user_id=current_user.user_id, conversation_id=conversation_id
            )
            if not conv:
                raise HTTPException(404, f"Conversation '{conversation_id}' not found.")
        return get_message_history(
            db,
            user_id=current_user.user_id,
            conversation_id=conversation_id,
            limit=limit,
        )

    rows = await asyncio.to_thread(_fetch)
    return {"messages": [_serialize_message(r) for r in rows]}
