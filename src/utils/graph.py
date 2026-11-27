import operator
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.utils.agent import AgentNode
from src.utils.llm import GeminiEngine


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    organization_name: str
    conversation_id: str
    file_name: Optional[str]
    pending_upload: bool
    tasks: list[dict[str, str]]
    task_instruction: str
    agent_outputs: Annotated[list[str], operator.add]


def orchestrator(state: AgentState):
    pass


def route_to_workers(state: AgentState):
    pass


def upload_agent(state: AgentState):
    pass


def rag_agent(state: AgentState):
    pass


def file_edit_agent(state: AgentState):
    pass


def final_answer_synthesizer_agent(state: AgentState):
    pass


def build_graph(
    gemini_engine: Optional[GeminiEngine] = None,
    checkpointer: Optional[BaseCheckpointSaver] = None,
):
    engine = gemini_engine or GeminiEngine()

    orchestrator_node = AgentNode(
        engine=engine,
        name="orchestrator",
        instructions=(
            "You are the orchestrator. Assign the user's request to agents "
            "- upload_agent:  uploaded PDF\n"
            "- rag_agent: answer questions about uploaded documents\n"
            "- file_edit_agent: edit PDF\n"
            "Return an empty task list if no worker agent is needed."
        ),
    )
    rag_node = AgentNode(
        engine=engine,
        name="rag_agent",
        instructions=(
            "You are a helpful PDF assistant. Answer the user's question using ONLY "
            "the provided context. Always cite the file name and page number."
        ),
        use_thinking=True,
    )
    file_edit_node = AgentNode(
        engine=engine,
        name="file_edit_agent",
        instructions=(
            "You are a PDF editing assistant. Parse and execute the user's "
            "natural-language PDF edit instruction."
        ),
    )
    final_answer_synthesizer_node = AgentNode(
        engine=engine,
        name="final_answer_synthesizer_agent",
        instructions=(
            "You are the final response synthesizer. Combine all worker agent outputs "
            "into a clear, concise final answer for the user, preserving any document "
            "names, page citations, and edit confirmations."
        ),
    )

    g = StateGraph(AgentState)

    g.add_node("orchestrator", orchestrator)
    g.add_node("upload_agent", upload_agent)
    g.add_node("rag_agent", rag_agent)
    g.add_node("file_edit_agent", file_edit_agent)
    g.add_node("final_answer_synthesizer_agent", final_answer_synthesizer_agent)

    g.add_edge(START, "orchestrator")
    g.add_conditional_edges(
        "orchestrator",
        route_to_workers,
        ["upload_agent", "rag_agent", "file_edit_agent", "final_answer_synthesizer_agent"],
    )
    for name in ("upload_agent", "rag_agent", "file_edit_agent"):
        g.add_edge(name, "final_answer_synthesizer_agent")
    g.add_edge("final_answer_synthesizer_agent", END)

    return g.compile(checkpointer=checkpointer)
