from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from travel_intelligence.agents.schemas import BookingStatus, Proposal


class JobStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    DONE = "DONE"
    FAILED = "FAILED"


FINAL_STATUSES = (JobStatus.DONE, JobStatus.FAILED)


class Usage(BaseModel):
    """Tokens y costo estimado de un job, sumando todas las llamadas al LLM (también las de la reanudación)."""

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = Field(default=0.0, description="Estimación: tokens × tarifa paga configurada. En el plan gratuito no se cobra")
    processing_seconds: float = Field(default=0.0, description="Tiempo que el worker estuvo ejecutando el grafo")

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            llm_calls=self.llm_calls + other.llm_calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=round(self.cost_usd + other.cost_usd, 6),
            processing_seconds=round(self.processing_seconds + other.processing_seconds, 1),
        )


class JobResult(BaseModel):
    answer: str | None
    proposal: Proposal | None = None
    booking_status: BookingStatus | None = None
    sources: list[str] = Field(default_factory=list)
    supervisor_steps: int


class Job(BaseModel):
    job_id: str
    agency_id: str
    conversation_id: str
    status: JobStatus
    message: str
    created_at: str
    updated_at: str
    approval_request: Proposal | None = None
    result: JobResult | None = None
    error: str | None = None
    usage: Usage = Field(default_factory=Usage)
    approved: bool | None = Field(default=None, description="Decisión del vendedor sobre la propuesta")
    approval_note: str | None = None
    trace_run_ids: list[str] = Field(default_factory=list, description="Ids de las trazas de LangSmith (una por ejecución del grafo)")


class Conversation(BaseModel):
    conversation_id: str
    agency_id: str
    client_reference: str | None = None
    created_at: str
    active_job_id: str | None = None


class QueueMessage(BaseModel):
    job_id: str
    action: Literal["run", "resume"]
    approved: bool | None = None
    note: str | None = None
    supersedes: str | None = None
