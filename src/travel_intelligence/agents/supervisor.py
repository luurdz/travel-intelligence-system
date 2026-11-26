import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from travel_intelligence.agents.prompts import SUPERVISOR_PROMPT
from travel_intelligence.agents.quality import validate_quote
from travel_intelligence.agents.schemas import NextAgent, QualityIssue, SupervisorDecision
from travel_intelligence.agents.state import QuoteContext, QuoteState

logger = logging.getLogger(__name__)

PENDING = "pendiente"


def last_answer(state: QuoteState, agent: str) -> str:
    """Último mensaje del agente en este turno, aunque no haya escrito su campo (por ejemplo, "Falta dato")."""
    return next((m.text for m in reversed(state["messages"]) if isinstance(m, AIMessage) and m.name == agent), PENDING)


def describe_state(state: QuoteState, issues: list[QualityIssue]) -> str:
    research = state.get("research")
    cost = state.get("cost_estimate")
    itinerary = state.get("itinerary")
    issues_text = "\n".join(f"- ({issue.agent}) {issue.message}" for issue in issues) or "ninguno"
    return (
        f"Pedido del vendedor:\n{state['request']}\n\n"
        f"Datos del investigador:\n{research.model_dump_json(indent=2) if research else PENDING}\n\n"
        f"Cálculo de costos (tool):\n{cost.model_dump_json() if cost else PENDING}\n\n"
        f"Última respuesta del analista:\n{last_answer(state, 'analyst')}\n\n"
        f"Itinerario:\n{itinerary.model_dump_json(indent=2) if itinerary else PENDING}\n\n"
        f"Última respuesta del planificador:\n{last_answer(state, 'planner')}\n\n"
        f"Problemas de la validación automática:\n{issues_text}"
    )


def fallback_route(state: QuoteState) -> NextAgent:
    """Ruta fija cuando el modelo no devuelve una decisión válida: el primer dato que falta, o FINISH."""
    research = state.get("research")
    if research is None:
        return "researcher"
    if not research.found_package:
        return "FINISH"
    if state.get("cost_estimate") is None:
        return "analyst"
    if state.get("itinerary") is None:
        return "planner"
    return "FINISH"


def apply_guards(decision: SupervisorDecision, state: QuoteState, issues: list[QualityIssue]) -> SupervisorDecision:
    """Reglas que no dependen del modelo: orden de los agentes y no terminar con problemas sin corregir."""
    research = state.get("research")
    if decision.next_agent in ("analyst", "planner"):
        if research is None:
            return SupervisorDecision(next_agent="researcher", reason="Faltan los datos del investigador.")
        if not research.found_package:
            return SupervisorDecision(next_agent="FINISH", reason="El paquete no está en la documentación: no se puede cotizar.")
    if decision.next_agent == "FINISH" and issues:
        issue = issues[0]
        return SupervisorDecision(next_agent=issue.agent, feedback=issue.message, reason="La validación automática encontró un problema.")
    if decision.next_agent == "FINISH" and state.get("cost_estimate") is not None and state.get("itinerary") is None:
        return SupervisorDecision(next_agent="planner", reason="Una cotización no se cierra sin itinerario.")
    return decision


def make_supervisor_node(llm: BaseChatModel, max_steps: int):
    router = llm.with_structured_output(SupervisorDecision)

    async def supervisor(state: QuoteState, runtime: Runtime[QuoteContext]) -> dict:
        step = state.get("step_count", 0) + 1
        issues = validate_quote(state)
        if step > max_steps:
            decision = SupervisorDecision(next_agent="FINISH", reason=f"Se alcanzó el tope de {max_steps} pasos.")
        else:
            prompt = SUPERVISOR_PROMPT.format(agency_name=runtime.context.agency.name)
            try:
                decision = await router.ainvoke([SystemMessage(prompt), HumanMessage(describe_state(state, issues))])
            except Exception as e:
                logger.warning("Supervisor without a valid decision, using the fixed route: %s", e)
                decision = SupervisorDecision(next_agent=fallback_route(state), reason="Ruta fija por error del modelo.")
            decision = apply_guards(decision, state, issues)
        content = f"-> {decision.next_agent}: {decision.reason}"
        if decision.feedback:
            content += f" | feedback: {decision.feedback}"
        logger.info("Step %d %s", step, content)
        return {
            "next_agent": decision.next_agent,
            "step_count": step,
            "issues": issues,
            "supervisor_feedback": decision.feedback or None,
            "messages": [AIMessage(content, name="supervisor")],
        }

    return supervisor
