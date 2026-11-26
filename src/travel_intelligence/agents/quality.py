"""Validaciones determinísticas de la cotización. Complementan la rúbrica que revisa el supervisor."""

import re
import unicodedata

from travel_intelligence.agents.schemas import QualityIssue
from travel_intelligence.agents.state import QuoteState

STOPWORDS = {"excursion", "visita", "paseo", "entrada", "con", "guia", "por", "del", "las", "los", "lado", "al", "a", "y", "de", "el", "la", "en"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def keywords(text: str) -> set[str]:
    return {word for word in re.findall(r"\w+", normalize(text)) if len(word) > 3 and word not in STOPWORDS}


def missing_excursions(excursions: list[str], itinerary_text: str) -> list[str]:
    """Excursiones de las que no aparece ninguna palabra clave en el itinerario."""
    words = keywords(itinerary_text)
    return [excursion for excursion in excursions if keywords(excursion) and not keywords(excursion) & words]


def validate_quote(state: QuoteState) -> list[QualityIssue]:
    research = state.get("research")
    if research is None or not research.found_package:
        return []
    issues = []
    cost = state.get("cost_estimate")
    if cost is not None:
        if research.price_per_person and cost.price_per_person != research.price_per_person:
            issues.append(QualityIssue(agent="analyst", message=f"El precio por persona usado ({cost.price_per_person}) no es el del paquete ({research.price_per_person})."))
        if research.nights and cost.nights != research.nights:
            issues.append(QualityIssue(agent="analyst", message=f"Las noches usadas ({cost.nights}) no son las del paquete ({research.nights})."))
    itinerary = state.get("itinerary")
    if itinerary is not None:
        if research.nights and len(itinerary.days) != research.nights + 1:
            issues.append(QualityIssue(agent="planner", message=f"El itinerario tiene {len(itinerary.days)} días y el paquete tiene {research.nights} noches: tienen que ser {research.nights + 1} días."))
        text = " ".join(f"{day.title} {' '.join(day.activities)}" for day in itinerary.days)
        for excursion in missing_excursions(research.excursions, text):
            issues.append(QualityIssue(agent="planner", message=f"Falta en el itinerario: {excursion}."))
    return issues
