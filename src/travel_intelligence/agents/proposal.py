"""Nodos finales: arma la propuesta (sin LLM) y pide la aprobación del vendedor."""

from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.graph import END
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from travel_intelligence.agents.schemas import ApprovalDecision, Proposal
from travel_intelligence.agents.state import QuoteContext, QuoteState


def build_proposal(state: QuoteState, agency_name: str) -> Proposal | None:
    research = state.get("research")
    cost = state.get("cost_estimate")
    if research is None or not research.found_package or cost is None:
        return None
    itinerary = state.get("itinerary")
    warnings = [issue.message for issue in state.get("issues") or []]
    if itinerary is None:
        warnings.append("La propuesta no tiene itinerario.")
    warnings += [f"No encontrado en la documentación: {item}" for item in research.missing]
    conditions = [*research.rules]
    for label, value in (("Pagos", research.payment_terms), ("Cancelación", research.cancellation_policy)):
        if value:
            conditions.append(f"{label}: {value}")
    return Proposal(
        agency_name=agency_name,
        package_name=research.package_name or "Paquete",
        people=cost.people,
        nights=cost.nights,
        cost=cost,
        includes=research.includes,
        itinerary=itinerary.days if itinerary else [],
        conditions=conditions,
        sources=research.sources,
        warnings=warnings,
    )


def render_proposal(proposal: Proposal) -> str:
    cost = proposal.cost
    lines = [
        f"{proposal.package_name} para {proposal.people} pasajero(s), {proposal.nights} noches.",
        f"Total: {cost.total} USD (seña {cost.deposit} USD, saldo {cost.balance} USD).",
    ]
    if cost.discount:
        lines.append(f"Incluye un descuento de {cost.discount} USD por pago contado.")
    lines += [f"Día {day.day}: {day.title}" for day in proposal.itinerary]
    lines += [f"Revisar: {warning}" for warning in proposal.warnings]
    return "\n".join(lines)


async def compose(state: QuoteState, runtime: Runtime[QuoteContext]) -> dict:
    proposal = build_proposal(state, runtime.context.agency.name)
    if proposal is None:
        research = state.get("research")
        answer = research.answer if research else "No pude resolver el pedido con la documentación de la agencia."
    else:
        answer = render_proposal(proposal)
    return {"proposal": proposal, "answer": answer, "messages": [AIMessage(answer, name="copilot")]}


def needs_approval(state: QuoteState) -> Literal["approval", "__end__"]:
    return "approval" if state.get("proposal") is not None else END


async def approval(state: QuoteState) -> dict:
    """Pausa el grafo hasta que el vendedor apruebe enviar la propuesta y registrar la reserva con la seña."""
    proposal = state["proposal"]
    decision = ApprovalDecision.model_validate(interrupt(proposal.model_dump(mode="json")))
    if decision.approved:
        status = "approved"
        text = f"Propuesta enviada al cliente y reserva registrada a la espera de la seña de {proposal.cost.deposit} USD."
    else:
        status = "rejected"
        text = "Propuesta rechazada por el vendedor: queda como borrador."
    if decision.note:
        text += f" Nota del vendedor: {decision.note}"
    return {"booking_status": status, "messages": [AIMessage(text, name="approval")]}
