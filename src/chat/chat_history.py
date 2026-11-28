"""Save and retrieve chat messages."""

from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from core.user import UserDetail
from src.models.db_models import Message, User


def save_message(
    db: Session,
    *,
    current_user: UserDetail,
    msg_query: str,
) -> Message:
    db.merge(User(**current_user.model_dump()))
    msg = Message(user_id=current_user.user_id, msg_query=msg_query, ai_response="")
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


def update_ai_response(
    db: Session,
    message_id: int,
    ai_response: str,
    agent_outputs: Optional[list[str]] = None,
) -> None:
    """Fill in the AI response and agent/tool outputs after the agent finishes."""
    msg = db.get(Message, message_id)
    if msg:
        msg.ai_response = ai_response
        msg.agent_outputs = agent_outputs
        db.commit()


def get_recent_messages(
    db: Session,
    *,
    user_id: str,
    limit: int = 5,
    exclude_id: Optional[int] = None,
) -> list[dict]:
    """Return the last `limit` messages (oldest-first) for LLM context."""
    q = db.query(Message).filter_by(user_id=user_id)
    if exclude_id is not None:
        q = q.filter(Message.id != exclude_id)
    rows = q.order_by(Message.created_at.desc(), Message.id.desc()).limit(limit).all()
    rows.reverse()

    history = []
    for r in rows:
        history.append({"role": "user", "content": r.msg_query})
        if r.ai_response:
            history.append({"role": "assistant", "content": r.ai_response})
    return history


def get_message_history(
    db: Session, *, user_id: str, limit: int = 20
) -> list[Message]:
    """Return full persisted message rows (oldest-first) for API retrieval."""
    rows = (
        db.query(Message)
        .filter_by(user_id=user_id)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()
    return rows
