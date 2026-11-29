"""Save and retrieve chat messages."""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy.orm import Session

from core.user import UserDetail
from src.models.db_models import Message, User


def save_message(
    db: Session,
    *,
    current_user: UserDetail,
    msg_query: str,
    ai_response: str = "",
    agent_outputs: Optional[list[str]] = None,
) -> Message:
    db.merge(User(**current_user.model_dump()))
    msg = Message(
        user_id=current_user.user_id,
        msg_query=msg_query,
        ai_response=ai_response,
        agent_outputs=agent_outputs,
    )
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
) -> list[BaseMessage]:
    """Return the last `limit` completed turns (oldest-first) as HumanMessage/AIMessage."""
    q = db.query(Message).filter_by(user_id=user_id).filter(Message.ai_response != "")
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
