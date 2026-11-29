"""Save and retrieve conversations, chat messages, and agent/tool steps."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy.orm import Session, selectinload

from core.user import UserDetail
from src.models.db_models import Conversation, Message, MessageStep, User


def _json_safe(value: Any) -> Any:
    """Ensure nested tool/agent payloads serialize cleanly into SQL JSON columns."""
    if value is None:
        return None
    return json.loads(json.dumps(value, default=str))


def _default_title(text: str) -> str:
    clean = " ".join(text.split())
    if len(clean) <= 80:
        return clean or "New conversation"
    return clean[:77].rstrip() + "..."


def create_conversation(
    db: Session,
    *,
    current_user: UserDetail,
    title: Optional[str] = None,
) -> Conversation:
    db.merge(User(**current_user.model_dump()))
    clean_title = (title or "").strip()[:256] or "New conversation"
    conv = Conversation(user_id=current_user.user_id, title=clean_title)
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


def get_conversation(
    db: Session, *, user_id: str, conversation_id: str
) -> Optional[Conversation]:
    return (
        db.query(Conversation)
        .filter_by(id=conversation_id, user_id=user_id)
        .first()
    )


def list_conversations(
    db: Session, *, user_id: str, limit: int = 50
) -> list[Conversation]:
    return (
        db.query(Conversation)
        .filter_by(user_id=user_id)
        .order_by(Conversation.updated_at.desc(), Conversation.created_at.desc())
        .limit(limit)
        .all()
    )


def delete_conversation(
    db: Session, *, user_id: str, conversation_id: str
) -> bool:
    conv = get_conversation(db, user_id=user_id, conversation_id=conversation_id)
    if not conv:
        return False
    db.delete(conv)
    db.commit()
    return True


def _persist_steps(
    db: Session,
    *,
    conversation_id: str,
    message_id: int,
    steps: Optional[list[dict[str, Any]]],
) -> None:
    for step in steps or []:
        db.add(
            MessageStep(
                conversation_id=conversation_id,
                message_id=message_id,
                role=step.get("role", "agent"),
                name=step.get("name", "unknown"),
                agent=step.get("agent"),
                input_data=_json_safe(step.get("input")),
                output_data=_json_safe(step.get("output")),
            )
        )


def save_message(
    db: Session,
    *,
    current_user: UserDetail,
    conversation_id: str,
    msg_query: str,
    ai_response: str = "",
    agent_outputs: Optional[list[str]] = None,
    tool_calls: Optional[list[dict[str, Any]]] = None,
    steps: Optional[list[dict[str, Any]]] = None,
) -> Message:
    db.merge(User(**current_user.model_dump()))
    conv = get_conversation(
        db, user_id=current_user.user_id, conversation_id=conversation_id
    )
    if not conv:
        raise ValueError(f"Conversation '{conversation_id}' not found.")

    if conv.title == "New conversation":
        conv.title = _default_title(msg_query)
    conv.updated_at = datetime.now(timezone.utc)

    msg = Message(
        conversation_id=conversation_id,
        user_id=current_user.user_id,
        msg_query=msg_query,
        ai_response=ai_response,
        agent_outputs=_json_safe(agent_outputs),
        tool_calls=_json_safe(tool_calls),
    )
    db.add(msg)
    db.flush()

    _persist_steps(
        db,
        conversation_id=conversation_id,
        message_id=msg.id,
        steps=steps,
    )
    db.commit()
    db.refresh(msg)
    _ = list(msg.steps)
    return msg


def update_ai_response(
    db: Session,
    message_id: int,
    ai_response: str,
    agent_outputs: Optional[list[str]] = None,
    tool_calls: Optional[list[dict[str, Any]]] = None,
    steps: Optional[list[dict[str, Any]]] = None,
) -> None:
    """Fill in the AI response and agent/tool outputs after the agent finishes."""
    msg = db.get(Message, message_id)
    if msg:
        msg.ai_response = ai_response
        msg.agent_outputs = _json_safe(agent_outputs)
        msg.tool_calls = _json_safe(tool_calls)
        _persist_steps(
            db,
            conversation_id=msg.conversation_id,
            message_id=msg.id,
            steps=steps,
        )
        db.commit()


def get_recent_messages(
    db: Session,
    *,
    user_id: str,
    conversation_id: str,
    limit: int = 5,
    exclude_id: Optional[int] = None,
) -> list[BaseMessage]:
    """Return the last `limit` completed turns (oldest-first) as HumanMessage/AIMessage."""
    q = (
        db.query(Message)
        .filter_by(user_id=user_id, conversation_id=conversation_id)
        .filter(Message.ai_response != "")
    )
    if exclude_id is not None:
        q = q.filter(Message.id != exclude_id)
    rows = q.order_by(Message.created_at.desc(), Message.id.desc()).limit(limit).all()
    rows.reverse()

    history: list[BaseMessage] = []
    for r in rows:
        history.append(HumanMessage(content=r.msg_query))
        history.append(AIMessage(content=r.ai_response))
    return history


def get_message_history(
    db: Session,
    *,
    user_id: str,
    conversation_id: Optional[str] = None,
    limit: int = 20,
) -> list[Message]:
    """Return full persisted message rows with ordered agent/tool steps (oldest-first)."""
    q = db.query(Message).options(selectinload(Message.steps)).filter_by(user_id=user_id)
    if conversation_id is not None:
        q = q.filter_by(conversation_id=conversation_id)
    rows = q.order_by(Message.created_at.desc(), Message.id.desc()).limit(limit).all()
    rows.reverse()
    return rows
