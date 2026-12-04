"""Nodos de los tres especialistas. Cada uno recibe solo su instrucción y los datos que necesita."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import create_react_agent
from langgraph.runtime import Runtime

from travel_intelligence.agents.prompts import ANALYST_PROMPT, EXTRACTION_PROMPT, PLANNER_PROMPT, RESEARCHER_PROMPT
from travel_intelligence.agents.schemas import Itinerary, ResearchNotes
from travel_intelligence.agents.state import QuoteContext, QuoteState
from travel_intelligence.agents.tools import make_quote_tool, make_search_tool

RESEARCH_RECURSION_LIMIT = 12

logger = logging.getLogger(__name__)


def with_feedback(text: str, state: QuoteState) -> str:
    feedback = state.get("supervisor_feedback")
    return f"{text}\n\nCorrecciones del supervisor:\n{feedback}" if feedback else text


def research_text(state: QuoteState) -> str:
    return state["research"].model_dump_json(indent=2, exclude={"answer"})


async def run_until_limit(agent, request: str) -> list[BaseMessage]:
    """Corre el agente ReAct. Si llega al límite de pasos, devuelve los mensajes que alcanzó a producir."""
    messages: list[BaseMessage] = [HumanMessage(request)]
    try:
        async for values in agent.astream(
            {"messages": messages}, {"recursion_limit": RESEARCH_RECURSION_LIMIT}, stream_mode="values"
        ):
            messages = values["messages"]
    except GraphRecursionError:
        logger.warning("Researcher reached %d steps, continuing with %d messages", RESEARCH_RECURSION_LIMIT, len(messages))
    return messages


def make_researcher_node(llm: BaseChatModel):
    extractor = llm.with_structured_output(ResearchNotes)

    async def researcher(state: QuoteState, runtime: Runtime[QuoteContext]) -> dict:
        agency = runtime.context.agency
        agent = create_react_agent(
            llm,
            [make_search_tool(runtime.context.rag)],
            prompt=RESEARCHER_PROMPT.format(agency_name=agency.name),
            name="researcher",
        )
        request = with_feedback(f"Pedido del vendedor:\n{state['request']}", state)
        messages = await run_until_limit(agent, request)
        # The search results and the agent's summary are turned into ResearchNotes in a separate call:
        # Gemini rejects a structured-output request whose history ends with a model turn.
        fragments = "\n\n".join(m.text for m in messages if isinstance(m, ToolMessage))
        summary = messages[-1].text if isinstance(messages[-1], AIMessage) else "sin resumen"
        notes: ResearchNotes = await extractor.ainvoke([
            SystemMessage(EXTRACTION_PROMPT),
            HumanMessage(f"{request}\n\nFragmentos encontrados:\n{fragments or 'ninguno'}\n\nResumen del investigador:\n{summary}"),
        ])
        update = {"research": notes, "messages": [AIMessage(notes.answer, name="researcher")]}
        previous = state.get("research")
        if previous is None or previous.package_name != notes.package_name:
            update |= {"itinerary": None, "cost_estimate": None}
        return update

    return researcher


def make_analyst_node(llm: BaseChatModel):
    async def analyst(state: QuoteState, runtime: Runtime[QuoteContext]) -> dict:
        agency = runtime.context.agency
        agent = create_react_agent(
            llm, [make_quote_tool(agency)], prompt=ANALYST_PROMPT.format(agency_name=agency.name), name="analyst"
        )
        text = with_feedback(f"Pedido del vendedor:\n{state['request']}\n\nDatos del paquete:\n{research_text(state)}", state)
        result = await agent.ainvoke({"messages": [HumanMessage(text)]})
        estimate = None
        for message in result["messages"]:
            if isinstance(message, ToolMessage) and message.name == "calculate_quote" and message.artifact is not None:
                estimate = message.artifact
        answer = AIMessage(result["messages"][-1].text, name="analyst")
        if estimate is None:
            return {"messages": [answer]}
        return {"cost_estimate": estimate, "messages": [answer]}

    return analyst


def make_planner_node(llm: BaseChatModel):
    structured = llm.with_structured_output(Itinerary)

    async def planner(state: QuoteState, runtime: Runtime[QuoteContext]) -> dict:
        prompt = PLANNER_PROMPT.format(agency_name=runtime.context.agency.name)
        text = f"Pedido del vendedor:\n{state['request']}\n\nDatos del paquete:\n{research_text(state)}"
        previous = state.get("itinerary")
        if previous and state.get("supervisor_feedback"):
            text += f"\n\nItinerario anterior:\n{previous.model_dump_json(indent=2)}"
        try:
            itinerary: Itinerary = await structured.ainvoke([SystemMessage(prompt), HumanMessage(with_feedback(text, state))])
        except Exception as e:
            logger.warning("Planner output rejected: %s", e)
            return {"messages": [AIMessage(f"Itinerario inválido: {type(e).__name__}. Hay que rehacerlo.", name="planner")]}
        summary = "\n".join(f"Día {d.day}: {d.title}" for d in itinerary.days)
        return {"itinerary": itinerary, "messages": [AIMessage(summary, name="planner")]}

    return planner
