
from __future__ import annotations

from sqlalchemy.orm import Session

from src.models.db_models import Message


def save_message(
    db: Session,
    *,
    user_id: str,
    conversation_id: str,
    msg_query: str,
) -> Message:
    """Insert a new user message (ai_response is NULL until the agent replies)."""
    msg = Message(
        user_id=user_id,
        conversation_id=conversation_id,
        msg_query=msg_query,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


def update_ai_response(db: Session, message_id: int, ai_response: str) -> None:
    """Fill in the AI response after the agent finishes."""
    msg = db.get(Message, message_id)
    if msg:
        msg.ai_response = ai_response
        db.commit()


def get_recent_messages(
    db: Session,
    *,
    user_id: str,
    conversation_id: str,
    limit: int = 5,
) -> list[dict]:
    """Return the last `limit` messages (oldest-first) for context."""
    rows = (
        db.query(Message)
        .filter_by(user_id=user_id, conversation_id=conversation_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()  # oldest first

    history = []
    for r in rows:
        history.append({"role": "user", "content": r.msg_query})
        if r.ai_response:
            history.append({"role": "assistant", "content": r.ai_response})
    return history

