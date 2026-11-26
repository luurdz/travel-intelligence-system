from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from travel_intelligence.agencies.models import AgencyProfile
from travel_intelligence.agents.schemas import CostEstimate
from travel_intelligence.agents.state import Retriever


class SearchInput(BaseModel):
    query: str = Field(min_length=3, max_length=300, description='Qué buscar, por ejemplo "paquete Cusco y Machu Picchu"')


class QuoteInput(BaseModel):
    price_per_person: float = Field(gt=0, le=100_000, description="Precio del paquete por persona en dólares, por ejemplo 1950")
    people: int = Field(ge=1, le=30, description="Cantidad de pasajeros")
    nights: int = Field(ge=1, le=60, description="Noches del paquete")
    extra_per_night: float = Field(default=0, ge=0, le=5_000, description="Extras por noche y por persona en dólares (por ejemplo, upgrade de hotel). 0 si no hay")
    high_season: bool = Field(default=False, description="true si la fecha del viaje cae en temporada alta según la documentación")
    pays_in_cash: bool = Field(default=False, description="true solo si el cliente dice que paga el total en efectivo o por transferencia")


def compute_quote(params: QuoteInput, agency: AgencyProfile) -> CostEstimate:
    surcharge = agency.high_season_surcharge if params.high_season else 0.0
    price = params.price_per_person * (1 + surcharge)
    subtotal = round((price + params.extra_per_night * params.nights) * params.people, 2)
    discount = round(subtotal * agency.cash_discount_rate, 2) if params.pays_in_cash else 0.0
    total = round(subtotal - discount, 2)
    deposit = round(total * agency.deposit_rate, 2)
    return CostEstimate(
        **params.model_dump(),
        high_season_surcharge=surcharge,
        subtotal=subtotal,
        discount=discount,
        total=total,
        deposit_rate=agency.deposit_rate,
        deposit=deposit,
        balance=round(total - deposit, 2),
    )


def make_search_tool(rag: Retriever) -> BaseTool:
    async def search_documentation(query: str) -> str:
        try:
            documents = await rag.aretrieve(query)
        except Exception as e:
            return f"ERROR: la búsqueda falló ({type(e).__name__}). Intentá de nuevo con otra consulta."
        if not documents:
            return f"No hay documentación para: {query}"
        return "\n\n".join(f"[{doc.metadata['source']}] {doc.page_content}" for doc in documents)

    return StructuredTool.from_function(
        coroutine=search_documentation,
        name="search_documentation",
        description=(
            "Busca en los documentos internos de la agencia: paquetes y destinos, precios, servicios opcionales, "
            "temporadas, formas de pago, seña, cancelaciones, seguros y equipaje. Devuelve fragmentos con el "
            "nombre del archivo entre corchetes."
        ),
        args_schema=SearchInput,
    )


def make_quote_tool(agency: AgencyProfile) -> BaseTool:
    async def calculate_quote(**kwargs) -> tuple[str, CostEstimate]:
        estimate = compute_quote(QuoteInput(**kwargs), agency)
        return estimate.model_dump_json(), estimate

    return StructuredTool.from_function(
        coroutine=calculate_quote,
        name="calculate_quote",
        description=(
            "Calcula el total del viaje, el descuento, la seña y el saldo con las reglas comerciales de la agencia "
            "(recargo de temporada alta, descuento por pago contado y porcentaje de seña). "
            "Usala siempre que haya que dar un precio. No hagas cuentas vos."
        ),
        args_schema=QuoteInput,
        response_format="content_and_artifact",
    )
