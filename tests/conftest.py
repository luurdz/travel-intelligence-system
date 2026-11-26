from pathlib import Path

import pytest

from travel_intelligence.agencies.models import AgencyProfile, load_agency_profile
from travel_intelligence.rag.ingest import load_chunk_metas
from travel_intelligence.rag.schemas import ChunkMetadata

AGENCIES_DIR = Path(__file__).parent.parent / "data" / "agencies"


@pytest.fixture(scope="session")
def rumbo_sur() -> AgencyProfile:
    return load_agency_profile(AGENCIES_DIR / "rumbo-sur")


@pytest.fixture(scope="session")
def andes_travel() -> AgencyProfile:
    return load_agency_profile(AGENCIES_DIR / "andes-travel")


@pytest.fixture(scope="session")
def rumbo_metas() -> list[ChunkMetadata]:
    return load_chunk_metas(AGENCIES_DIR / "rumbo-sur")


@pytest.fixture(scope="session")
def andes_metas() -> list[ChunkMetadata]:
    return load_chunk_metas(AGENCIES_DIR / "andes-travel")


@pytest.fixture(scope="session")
def settings():
    """Settings reales del .env. Saltea el test si faltan las claves."""
    from travel_intelligence.settings import get_settings

    try:
        return get_settings()
    except Exception as e:
        pytest.skip(f"Configuration not available: {e}")
