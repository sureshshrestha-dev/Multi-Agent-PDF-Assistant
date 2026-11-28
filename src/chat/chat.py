
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException
from langchain_core.messages import HumanMessage
from sqlalchemy.orm import Session

from core.db import get_db
from core.user import UserDetail, get_current_user
from src.chat.chat_history import (
    get_recent_messages,
    save_message,
    update_ai_response,
)
from src.agents.graph import build_graph

router = APIRouter()


@router.post("/chat")
async def chat(
    query: Annotated[str, Form()],
    current_user: UserDetail = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    user_query = query.strip()
    ai_text = ""
    msg_row = save_message(db, user_id=current_user.user_id, msg_query=user_query)
    history = get_recent_messages(db, user_id=current_user.user_id, limit=5)

    history_msg = ""
    chat_history = [h for h in history if h["content"] != user_query]
    if chat_history:
        history_msg = "Recent conversation:\n" + "\n".join(
            f"{h['role'].upper()}: {h['content']}" for h in chat_history
        )
    graph = build_graph()
    result = graph.invoke(
        {
            "messages": [HumanMessage(content=f"{history_msg}\n\n{user_query}".strip())],
            "current_user": current_user,
        }
    )
    if result.get("messages"):
        last_msg = result["messages"][-1]
        ai_text = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
    update_ai_response(db, msg_row.id, ai_text)

    return {
        "query": user_query,
        "response": ai_text,
    }
