from typing import Literal

from pydantic import BaseModel, Field

from travel_intelligence.jobs.models import JobStatus


class ConversationCreate(BaseModel):
    client_reference: str | None = Field(default=None, max_length=100, description="Referencia del cliente en el sistema de la agencia (opcional)")


class MessageCreate(BaseModel):
    text: str = Field(min_length=3, max_length=2000, description="Pedido del vendedor, por ejemplo 'Cotizá Cusco para 2 en mayo con upgrade de hotel'")


class ApprovalCreate(BaseModel):
    approved: bool = Field(description="true envía la propuesta al cliente y registra la reserva con la seña; false la deja como borrador")
    note: str | None = Field(default=None, max_length=500, description="Comentario del vendedor")


class JobAccepted(BaseModel):
    job_id: str
    conversation_id: str
    status: JobStatus


class ConversationMessage(BaseModel):
    role: Literal["seller", "copilot", "agent"]
    name: str | None = Field(default=None, description="Agente que escribió el mensaje (supervisor, researcher, ...)")
    text: str


class ConversationOut(BaseModel):
    conversation_id: str
    agency_id: str
    client_reference: str | None
    created_at: str
    active_job_id: str | None
    messages: list[ConversationMessage] = Field(default_factory=list)


class AgencyOut(BaseModel):
    agency_id: str
    name: str
    deposit_rate: float
    cash_discount_rate: float
    high_season_surcharge: float


class UiConfig(BaseModel):
    demo_keys: dict[str, str] | None = Field(default=None, description="API keys locales por agencia (solo con DEMO_LOCAL_KEYS y desde localhost)")
    trace_url_template: str | None = Field(default=None, description="URL de una traza de LangSmith con {run_id} para completar")
    llm_model: str | None = None
    llm_input_price_per_mtok: float = Field(default=0.0, description="Tarifa paga usada para estimar el costo (0 = no se estima)")
    llm_output_price_per_mtok: float = 0.0


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    redis: bool
    worker: bool = Field(description="El worker escribió su latido en los últimos 30 segundos")
    tracing: bool
    version: str
