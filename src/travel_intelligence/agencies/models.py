from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

AGENCY_FILE = "agency.json"


class AgencyProfile(BaseModel):
    """Datos y reglas comerciales de una agencia cliente del sistema."""

    model_config = ConfigDict(frozen=True)

    agency_id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{2,39}$", description="Identificador de la agencia, en minúsculas")
    name: str = Field(min_length=1, description="Nombre comercial de la agencia")
    deposit_rate: float = Field(gt=0, lt=1, description="Seña para confirmar la reserva, como fracción del total")
    cash_discount_rate: float = Field(ge=0, lt=1, description="Descuento por pago total en efectivo o transferencia")
    high_season_surcharge: float = Field(ge=0, le=1, description="Recargo de temporada alta, como fracción del precio")

    @property
    def namespace(self) -> str:
        """Namespace de Pinecone con los documentos de la agencia."""
        return self.agency_id


def load_agency_profile(agency_dir: Path) -> AgencyProfile:
    return AgencyProfile.model_validate_json((agency_dir / AGENCY_FILE).read_text(encoding="utf-8"))


def list_agency_dirs(data_dir: Path) -> list[Path]:
    return sorted(path.parent for path in data_dir.glob(f"*/{AGENCY_FILE}"))
