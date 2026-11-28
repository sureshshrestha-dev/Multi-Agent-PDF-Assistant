from typing import Literal, Optional

from pydantic import BaseModel, Field


class Task(BaseModel):
    agent: Literal["rag_agent", "file_edit_agent"]
    instruction: str = Field(description="What this agent should do")


class TaskPlan(BaseModel):
    tasks: list[Task] = Field(default_factory=list)


class EditPlan(BaseModel):
    operation: Literal["replace_text", "add_content", "remove_content"]
    file_name: Optional[str] = None
    find: Optional[str] = Field(None, description="Text to replace or remove")
    replace_with: Optional[str] = Field(None, description="Replacement or new content")
    pages: list[int] = Field(default_factory=list, description="1-based page numbers")
