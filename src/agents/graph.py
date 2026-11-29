import operator
from functools import partial
from typing import Annotated, Any, Optional, TypedDict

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
    LIST_PDFS_SCHEMA,
    SEARCH_DATABASE_SCHEMA,
    edit_pdf,
    list_pdfs,
    search_database,
)
from src.models.agent import TaskPlan

SYNTH = "synthesizer"
MAX_AGENT_CALLS = 3


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    current_user: UserDetail
    file_name: Optional[str]
    available_files: list[dict[str, str]]
    tasks: list[dict[str, str]]
    task_instruction: str
    agent_outputs: Annotated[list[str], operator.add]
    tool_calls: Annotated[list[dict[str, Any]], operator.add]
    steps: Annotated[list[dict[str, Any]], operator.add]


def _files_context(state: AgentState) -> str:
    """Format active and uploaded file context for worker prompts."""
    parts: list[str] = []
    if active := state.get("file_name"):
        parts.append(f"Active file: {active}")
    elif state.get("available_files"):
        parts.append("Active file: All uploaded PDFs (search across all)")
    if available := state.get("available_files"):
        listed = ", ".join(
            f"{f['original_name']} ({f['file_name']})" for f in available
        )
        parts.append(f"Uploaded files: {listed}")
    return "\n".join(parts)


def _worker_trace_payload(
    agent_name: str,
    instruction: str,
    answer: str,
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build merged state update with agent summary, tool_calls, and step records."""
    tool_entries = [{"agent": agent_name, **t} for t in trace]
    step_entries = [
        {
            "role": "tool",
            "name": t["tool"],
            "agent": agent_name,
            "input": t.get("args"),
            "output": t["result"] if "result" in t else {"error": t.get("error")},
        }
        for t in trace
    ]
    step_entries.append(
        {
            "role": "agent",
            "name": agent_name,
            "agent": agent_name,
            "input": instruction,
            "output": answer,
        }
    )
    return {
        "agent_outputs": [f"[{agent_name}] {answer}"],
        "tool_calls": tool_entries,
        "steps": step_entries,
    }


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
    tasks = [t.model_dump() for t in plan.tasks][:MAX_AGENT_CALLS]
    return {
        "tasks": tasks,
        "steps": [
            {
                "role": "supervisor",
                "name": "supervisor",
                "agent": "supervisor",
                "input": prompt,
                "output": tasks,
            }
        ],
    }


async def rag_agent(state: AgentState) -> dict:
    files_ctx = _files_context(state)
    prompt = f"Question: {state['task_instruction']}"
    if files_ctx:
        prompt = f"{files_ctx}\n\n{prompt}"
    trace: list[dict[str, Any]] = []
    try:
        answer = await agenerate(
            RAG_PROMPT,
            user_prompt=prompt,
            tools=[SEARCH_DATABASE_SCHEMA, LIST_PDFS_SCHEMA],
            tool_executor={
                "search_database": partial(
                    search_database,
                    current_user=state["current_user"],
                    pdf_name=state.get("file_name"),
                ),
                "list_pdfs": partial(
                    list_pdfs,
                    current_user=state["current_user"],
                ),
            },
            tool_trace=trace,
            thinking_budget=1024,
            max_tool_rounds=MAX_AGENT_CALLS,
        )
    except Exception as exc:
        answer = f"Search failed: {exc}"
    return _worker_trace_payload("rag_agent", state["task_instruction"], answer, trace)


async def file_edit_agent(state: AgentState) -> dict:
    files_ctx = _files_context(state) or "Active file: None"
    trace: list[dict[str, Any]] = []

    def _run_edit_pdf(**kwargs: Any) -> str:
        try:
            return edit_pdf(
                current_user=state["current_user"],
                default_pdf_name=state.get("file_name"),
                **kwargs,
            )
        except ValueError as exc:
            target = kwargs.get("pdf_name") or state.get("file_name") or "PDF"
            return f"Edit failed for '{target}': {exc}"

    try:
        result = await agenerate(
            FILE_EDIT_PROMPT,
            user_prompt=f"{files_ctx}\n\nInstruction: {state['task_instruction']}",
            tools=[LIST_PDFS_SCHEMA, EDIT_PDF_SCHEMA],
            tool_executor={
                "list_pdfs": partial(
                    list_pdfs,
                    current_user=state["current_user"],
                ),
                "edit_pdf": _run_edit_pdf,
            },
            tool_trace=trace,
            max_tool_rounds=MAX_AGENT_CALLS,
        )
    except Exception as exc:
        result = f"Edit failed: {exc}"
    return _worker_trace_payload("file_edit_agent", state["task_instruction"], result, trace)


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
        for t in state.get("tasks", [])[:MAX_AGENT_CALLS]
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
