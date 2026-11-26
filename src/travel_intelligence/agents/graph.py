from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy
from pydantic import ValidationError

from travel_intelligence.agents.proposal import approval, compose, needs_approval
from travel_intelligence.agents.schemas import NextAgent
from travel_intelligence.agents.specialists import make_analyst_node, make_planner_node, make_researcher_node
from travel_intelligence.agents.state import QuoteContext, QuoteState
from travel_intelligence.agents.supervisor import make_supervisor_node

SPECIALISTS = ("researcher", "analyst", "planner")


def build_request(state: QuoteState) -> str:
    """Pedido del turno con el contexto de la conversación: el primer pedido y los mensajes que siguieron."""
    requests = [m.text for m in state["messages"] if isinstance(m, HumanMessage)]
    if len(requests) == 1:
        return requests[0]
    follow_ups = "\n".join(f"- {text}" for text in requests[1:])
    return f"Pedido original:\n{requests[0]}\n\nMensajes posteriores del vendedor (el último manda):\n{follow_ups}"


async def start_turn(state: QuoteState) -> dict:
    """Empieza un turno: arma el pedido y limpia lo que hay que recalcular.

    Los datos del investigador y el itinerario se conservan: si el paquete cambia, el investigador los descarta.
    """
    return {
        "request": build_request(state),
        "cost_estimate": None,
        "issues": [],
        "step_count": 0,
        "supervisor_feedback": None,
        "proposal": None,
        "answer": None,
        "booking_status": None,
    }


def route(state: QuoteState) -> NextAgent:
    return state["next_agent"]


def is_transient(error: Exception) -> bool:
    """Errores que vale la pena reintentar: timeouts, red y límites o caídas del proveedor (429, 5xx)."""
    if isinstance(error, (ValidationError, ValueError, TypeError, KeyError, AssertionError)):
        return False
    text = str(error)
    return isinstance(error, (TimeoutError, ConnectionError, OSError)) or any(code in text for code in ("429", "500", "502", "503", "504"))


LLM_RETRY = RetryPolicy(max_attempts=3, initial_interval=5.0, backoff_factor=2.0, retry_on=is_transient)


def build_quote_graph(llm: BaseChatModel, max_steps: int, checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    graph = StateGraph(QuoteState, context_schema=QuoteContext)
    graph.add_node("start_turn", start_turn)
    graph.add_node("supervisor", make_supervisor_node(llm, max_steps), retry_policy=LLM_RETRY)
    graph.add_node("researcher", make_researcher_node(llm), retry_policy=LLM_RETRY)
    graph.add_node("analyst", make_analyst_node(llm), retry_policy=LLM_RETRY)
    graph.add_node("planner", make_planner_node(llm), retry_policy=LLM_RETRY)
    graph.add_node("compose", compose)
    graph.add_node("approval", approval)

    graph.add_edge(START, "start_turn")
    graph.add_edge("start_turn", "supervisor")
    graph.add_conditional_edges(
        "supervisor", route, {"researcher": "researcher", "analyst": "analyst", "planner": "planner", "FINISH": "compose"}
    )
    for agent in SPECIALISTS:
        graph.add_edge(agent, "supervisor")
    graph.add_conditional_edges("compose", needs_approval, ["approval", END])
    graph.add_edge("approval", END)
    return graph.compile(checkpointer=checkpointer)
