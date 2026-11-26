from typing import Literal

from pydantic import BaseModel, Field, model_validator

NextAgent = Literal["researcher", "analyst", "planner", "FINISH"]
Specialist = Literal["researcher", "analyst", "planner"]
BookingStatus = Literal["approved", "rejected"]


class ResearchNotes(BaseModel):
    """Salida del investigador: solo datos que aparecen en los documentos de la agencia."""

    found_package: bool = Field(description="true si el pedido es sobre un paquete y ese paquete está en la documentación")
    package_name: str | None = Field(default=None, description="Nombre del paquete, como figura en la documentación")
    nights: int | None = Field(default=None, gt=0, description="Noches del paquete")
    price_per_person: float | None = Field(default=None, gt=0, description="Precio por persona en dólares, temporada baja")
    includes: list[str] = Field(default_factory=list, description="Qué incluye el paquete: hotel, comidas, traslados")
    excursions: list[str] = Field(default_factory=list, description="Excursiones y visitas incluidas, una por elemento")
    rules: list[str] = Field(default_factory=list, description="Reglas, plazos y recomendaciones del paquete, casi textuales")
    optional_services: list[str] = Field(default_factory=list, description="Servicios opcionales que pide el cliente, con su precio")
    high_season: str | None = Field(default=None, description="Fechas de temporada alta y su recargo, si la documentación lo dice")
    payment_terms: str | None = Field(default=None, description="Seña, saldo, formas de pago y descuentos")
    cancellation_policy: str | None = Field(default=None, description="Resumen de la política de cancelación")
    answer: str = Field(description="Respuesta breve al pedido con los datos encontrados")
    sources: list[str] = Field(default_factory=list, description="Archivos de donde salen los datos, por ejemplo 'paquetes_y_destinos.md'")
    missing: list[str] = Field(default_factory=list, description="Datos que se buscaron y no están en la documentación")


class CostEstimate(BaseModel):
    """Resultado de la tool calculate_quote. Las tasas salen de la configuración de la agencia, no del LLM."""

    price_per_person: float = Field(gt=0)
    people: int = Field(ge=1)
    nights: int = Field(ge=1)
    extra_per_night: float = Field(ge=0)
    high_season: bool
    pays_in_cash: bool
    high_season_surcharge: float = Field(ge=0)
    subtotal: float = Field(ge=0)
    discount: float = Field(ge=0)
    total: float = Field(ge=0)
    deposit_rate: float = Field(gt=0, lt=1)
    deposit: float = Field(ge=0)
    balance: float = Field(ge=0)
    currency: Literal["USD"] = "USD"


class ItineraryDay(BaseModel):
    day: int = Field(ge=1, description="Número de día, desde 1")
    title: str = Field(min_length=1, description="Título corto del día")
    activities: list[str] = Field(default_factory=list, description="Actividades del día, solo las del paquete")


class Itinerary(BaseModel):
    days: list[ItineraryDay] = Field(min_length=1, description="Un elemento por día, en orden")

    @model_validator(mode="after")
    def days_are_consecutive(self) -> "Itinerary":
        numbers = [day.day for day in self.days]
        if numbers != list(range(1, len(numbers) + 1)):
            raise ValueError(f"days must be numbered 1..{len(numbers)} in order, got {numbers}")
        return self


class QualityIssue(BaseModel):
    agent: Specialist = Field(description="Agente que tiene que corregirlo")
    message: str


class SupervisorDecision(BaseModel):
    next_agent: NextAgent = Field(description="Agente que trabaja ahora, o FINISH si el pedido está resuelto y cumple la rúbrica")
    feedback: str = Field(default="", description="Qué tiene que corregir el agente elegido. Vacío si no hay nada que corregir")
    reason: str = Field(description="Por qué se eligió ese agente, en una oración")


class Proposal(BaseModel):
    """Propuesta comercial que el vendedor revisa antes de enviarla al cliente."""

    agency_name: str
    package_name: str
    people: int = Field(ge=1)
    nights: int = Field(ge=1)
    cost: CostEstimate
    includes: list[str]
    itinerary: list[ItineraryDay]
    conditions: list[str] = Field(description="Reglas del paquete, condiciones de pago y de cancelación")
    sources: list[str]
    warnings: list[str] = Field(description="Problemas que el vendedor tiene que revisar antes de enviar")


class ApprovalDecision(BaseModel):
    approved: bool
    note: str | None = Field(default=None, max_length=500)
