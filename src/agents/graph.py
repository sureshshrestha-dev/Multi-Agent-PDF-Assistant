import operator
from functools import partial
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send

from core.llm import agenerate
from core.user import UserDetail
from src.agents.prompt import (
    FILE_EDIT_PROMPT,
    ORCHESTRATOR_PROMPT,
    RAG_PROMPT,
    SYNTHESIZER_PROMPT,
)
from src.agents.tools import (
    EDIT_PDF_SCHEMA,
    SEARCH_DATABASE_SCHEMA,
    edit_pdf,
    search_database,
)
from src.models.agent import TaskPlan

SYNTH = "synthesizer"


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    current_user: UserDetail
    file_name: Optional[str]
    available_files: list[dict[str, str]]
    tasks: list[dict[str, str]]
    task_instruction: str
    agent_outputs: Annotated[list[str], operator.add]


def _files_context(state: AgentState) -> str:
    """Format active and uploaded file context for worker prompts."""
    parts: list[str] = []
    if active := state.get("file_name"):
        parts.append(f"Active file: {active}")
    if available := state.get("available_files"):
        listed = ", ".join(
            f"{f['original_name']} ({f['file_name']})" for f in available
        )
        parts.append(f"Uploaded files: {listed}")
    return "\n".join(parts)


async def supervisor(state: AgentState) -> dict:
    files_ctx = _files_context(state)
    prompt = state["messages"][-1].content
    if files_ctx:
        prompt = f"{prompt}\n\n{files_ctx}"
    plan = await agenerate(
        ORCHESTRATOR_PROMPT,
        user_prompt=prompt,
        history=state["messages"][:-1],
        schema=TaskPlan,
    )
    return {"tasks": [t.model_dump() for t in plan.tasks]}


async def rag_agent(state: AgentState) -> dict:
    files_ctx = _files_context(state)
    prompt = f"Question: {state['task_instruction']}"
    if files_ctx:
        prompt = f"{files_ctx}\n\n{prompt}"
    try:
        answer = await agenerate(
            RAG_PROMPT,
            user_prompt=prompt,
            tools=[SEARCH_DATABASE_SCHEMA],
            tool_executor={
                "search_database": partial(
                    search_database,
                    current_user=state["current_user"],
                    pdf_name=state.get("file_name"),
                )
            },
            thinking_budget=1024,
        )
    except Exception as exc:
        answer = f"Search failed: {exc}"
    return {"agent_outputs": [f"[rag_agent] {answer}"]}


async def file_edit_agent(state: AgentState) -> dict:
    files_ctx = _files_context(state) or "Active file: None"
    try:
        result = await agenerate(
            FILE_EDIT_PROMPT,
            user_prompt=f"{files_ctx}\n\nInstruction: {state['task_instruction']}",
            tools=[EDIT_PDF_SCHEMA],
            tool_executor={"edit_pdf": edit_pdf},
        )
    except Exception as exc:
        result = f"Edit failed: {exc}"
    return {"agent_outputs": [f"[file_edit_agent] {result}"]}


async def synthesizer(state: AgentState) -> dict:
    outputs = state.get("agent_outputs") or []
    context = (
        "Worker outputs:\n" + "\n\n".join(outputs)
        if outputs
        else "No worker agents ran. Reply conversationally based on the conversation history."
    )
    answer = await agenerate(
        SYNTHESIZER_PROMPT,
        user_prompt=f"User: {state['messages'][-1].content}\n\n{context}",
        history=state["messages"][:-1],
    )
    return {"messages": [AIMessage(answer)]}



def dispatch(state: AgentState):
    sends = [
        Send(t["agent"], {**state, "task_instruction": t["instruction"]})
        for t in state.get("tasks", [])
    ]
    return sends or SYNTH


def build_graph():
    g = StateGraph(AgentState)

    g.add_node("supervisor", supervisor)
    g.add_node("rag_agent", rag_agent)
    g.add_node("file_edit_agent", file_edit_agent)
    g.add_node(SYNTH, synthesizer)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", dispatch, ["rag_agent", "file_edit_agent", SYNTH])
    g.add_edge("rag_agent", SYNTH)
    g.add_edge("file_edit_agent", SYNTH)
    g.add_edge(SYNTH, END)

    return g.compile()


graph = build_graph()
