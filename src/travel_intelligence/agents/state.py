from dataclasses import dataclass
from typing import Protocol

from langchain_core.documents import Document
from langgraph.graph import MessagesState

from travel_intelligence.agencies.models import AgencyProfile
from travel_intelligence.agents.schemas import (
    BookingStatus,
    CostEstimate,
    Itinerary,
    NextAgent,
    Proposal,
    QualityIssue,
    ResearchNotes,
)


class Retriever(Protocol):
    async def aretrieve(self, question: str) -> list[Document]: ...


@dataclass(frozen=True)
class QuoteContext:
    """Datos de la ejecución que no se guardan en el checkpoint: la agencia y su RAG."""

    agency: AgencyProfile
    rag: Retriever


class QuoteState(MessagesState):
    request: str
    research: ResearchNotes | None
    cost_estimate: CostEstimate | None
    itinerary: Itinerary | None
    issues: list[QualityIssue]
    next_agent: NextAgent
    step_count: int
    supervisor_feedback: str | None
    proposal: Proposal | None
    answer: str | None
    booking_status: BookingStatus | None
