import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from tests.fakes import FakeRAG, ScriptedChatModel, call
from travel_intelligence.agents.graph import build_quote_graph, build_request
from travel_intelligence.agents.proposal import build_proposal
from travel_intelligence.agents.quality import missing_excursions, validate_quote
from travel_intelligence.agents.schemas import Itinerary, ItineraryDay, ResearchNotes, SupervisorDecision
from travel_intelligence.agents.state import QuoteContext
from travel_intelligence.agents.supervisor import apply_guards, fallback_route
from travel_intelligence.agents.tools import QuoteInput, compute_quote, make_quote_tool

CUSCO_NOTES = dict(
    found_package=True,
    package_name="Cusco y Machu Picchu",
    nights=7,
    price_per_person=1950,
    includes=["Hotel tres estrellas con desayuno"],
    excursions=["Tren a Aguas Calientes", "Entrada a Machu Picchu con guía", "Excursión al Valle Sagrado"],
    rules=["No planificar actividades exigentes el primer día."],
    payment_terms="Seña del 30%, saldo 20 días antes.",
    answer="El paquete Cusco y Machu Picchu tiene 7 noches y cuesta 1950 USD por persona.",
    sources=["paquetes_y_destinos.md"],
)
CUSCO_DAYS = [
    {"day": 1, "title": "Llegada y descanso", "activities": ["Traslado al hotel"]},
    {"day": 2, "title": "Valle Sagrado", "activities": ["Excursión al Valle Sagrado"]},
    {"day": 3, "title": "Tren a Aguas Calientes", "activities": ["Tren a Aguas Calientes"]},
    {"day": 4, "title": "Machu Picchu", "activities": ["Visita guiada a Machu Picchu"]},
    {"day": 5, "title": "Día libre", "activities": []},
    {"day": 6, "title": "Día libre", "activities": []},
    {"day": 7, "title": "Día libre", "activities": []},
    {"day": 8, "title": "Regreso", "activities": ["Traslado al aeropuerto"]},
]
CUSCO_DOC = Document(page_content="Cusco y Machu Picchu — 7 noches. Precio: 1.950 dólares.", metadata={"source": "paquetes_y_destinos.md"})


# Tool: price rules come from the agency, not from the model

def test_quote_matches_the_unit_6_example(rumbo_sur):
    estimate = compute_quote(QuoteInput(price_per_person=1950, people=2, nights=7, extra_per_night=35), rumbo_sur)
    assert (estimate.total, estimate.deposit, estimate.balance) == (4390, 1317, 3073)


def test_quote_applies_high_season_cash_discount_and_agency_deposit(andes_travel):
    estimate = compute_quote(QuoteInput(price_per_person=1000, people=2, nights=4, high_season=True, pays_in_cash=True), andes_travel)
    assert estimate.subtotal == 2400  # 1000 + 20% surcharge, 2 people
    assert estimate.discount == 192  # 8% cash discount of Andes Travel
    assert estimate.total == 2208
    assert estimate.deposit == round(2208 * 0.40, 2)


@pytest.mark.parametrize("args", [{"price_per_person": -1}, {"people": 0}, {"people": 50}, {"nights": 0}])
def test_quote_input_rejects_invalid_values(args):
    with pytest.raises(ValidationError):
        QuoteInput(**({"price_per_person": 1000, "people": 2, "nights": 4} | args))


async def test_invalid_tool_call_returns_an_error_to_the_model(rumbo_sur):
    tool = make_quote_tool(rumbo_sur)
    with pytest.raises(ValidationError):
        await tool.ainvoke({"price_per_person": 1950, "people": 0, "nights": 7})


# Itinerary and deterministic quality checks

def test_itinerary_days_must_be_consecutive():
    with pytest.raises(ValidationError):
        Itinerary(days=[ItineraryDay(day=1, title="a"), ItineraryDay(day=3, title="b")])


def test_missing_excursion_is_detected():
    text = "Llegada. Valle Sagrado. Tren a Aguas Calientes."
    assert missing_excursions(CUSCO_NOTES["excursions"], text) == ["Entrada a Machu Picchu con guía"]


def test_validation_flags_wrong_nights_and_day_count(rumbo_sur):
    state = {
        "research": ResearchNotes(**CUSCO_NOTES),
        "cost_estimate": compute_quote(QuoteInput(price_per_person=1950, people=2, nights=6), rumbo_sur),
        "itinerary": Itinerary(days=CUSCO_DAYS[:7]),
    }
    issues = validate_quote(state)
    assert [issue.agent for issue in issues] == ["analyst", "planner"]


def test_validation_passes_a_correct_quote(rumbo_sur):
    state = {
        "research": ResearchNotes(**CUSCO_NOTES),
        "cost_estimate": compute_quote(QuoteInput(price_per_person=1950, people=2, nights=7), rumbo_sur),
        "itinerary": Itinerary(days=CUSCO_DAYS),
    }
    assert validate_quote(state) == []


# Supervisor guards

def test_supervisor_cannot_finish_with_open_issues(rumbo_sur):
    state = {"research": ResearchNotes(**CUSCO_NOTES), "itinerary": Itinerary(days=CUSCO_DAYS[:7])}
    decision = apply_guards(SupervisorDecision(next_agent="FINISH", reason="ok"), state, validate_quote(state))
    assert decision.next_agent == "planner"
    assert "8 días" in decision.feedback


def test_supervisor_cannot_close_a_quote_without_itinerary(rumbo_sur):
    state = {
        "research": ResearchNotes(**CUSCO_NOTES),
        "cost_estimate": compute_quote(QuoteInput(price_per_person=1950, people=4, nights=7), rumbo_sur),
    }
    decision = apply_guards(SupervisorDecision(next_agent="FINISH", reason="ok"), state, validate_quote(state))
    assert decision.next_agent == "planner"


async def test_follow_up_turn_keeps_package_data_and_recalculates_the_price(rumbo_sur):
    graph = build_quote_graph(ScriptedChatModel(responses=quote_script() + [
        call("SupervisorDecision", next_agent="analyst", reason="Cambió la cantidad de pasajeros."),
        call("calculate_quote", price_per_person=1950, people=3, nights=7, extra_per_night=35),
        AIMessage("Total recalculado."),
        call("SupervisorDecision", next_agent="FINISH", reason="Listo."),
    ]), max_steps=8, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "conv-5"}}
    context = QuoteContext(agency=rumbo_sur, rag=FakeRAG([CUSCO_DOC]))
    await graph.ainvoke({"messages": [HumanMessage("Cusco para 2 con upgrade")]}, config, context=context)
    await graph.ainvoke(Command(resume={"approved": False}), config, context=context)

    state = await graph.ainvoke({"messages": [HumanMessage("Ahora son 3")]}, config, context=context)

    assert "Cusco para 2 con upgrade" in state["request"] and "Ahora son 3" in state["request"]
    assert state["proposal"].cost.total == 6585
    assert len(state["proposal"].itinerary) == 8
    assert state["proposal"].warnings == []


def test_supervisor_does_not_quote_a_package_that_is_not_in_the_docs():
    state = {"research": ResearchNotes(found_package=False, answer="No hay paquete a Japón.")}
    decision = apply_guards(SupervisorDecision(next_agent="analyst", reason="x"), state, [])
    assert decision.next_agent == "FINISH"
    assert fallback_route(state) == "FINISH"


def test_build_request_keeps_the_conversation_context():
    state = {"messages": [HumanMessage("Cusco para 2"), AIMessage("..."), HumanMessage("Ahora somos 3")]}
    request = build_request(state)
    assert "Cusco para 2" in request and "Ahora somos 3" in request


def test_proposal_lists_missing_data_as_warnings(rumbo_sur):
    state = {
        "research": ResearchNotes(**CUSCO_NOTES, missing=["precio del asiento extra"]),
        "cost_estimate": compute_quote(QuoteInput(price_per_person=1950, people=2, nights=7), rumbo_sur),
        "itinerary": Itinerary(days=CUSCO_DAYS),
        "issues": [],
    }
    proposal = build_proposal(state, rumbo_sur.name)
    assert proposal.warnings == ["No encontrado en la documentación: precio del asiento extra"]
    assert "Pagos: Seña del 30%, saldo 20 días antes." in proposal.conditions


# Full graph with a scripted model: supervisor -> researcher -> analyst -> planner -> compose -> approval

def quote_script() -> list[AIMessage]:
    return [
        call("SupervisorDecision", next_agent="researcher", reason="Faltan datos."),
        call("search_documentation", query="paquete Cusco y Machu Picchu"),
        AIMessage("Encontré el paquete."),
        call("ResearchNotes", **CUSCO_NOTES),
        call("SupervisorDecision", next_agent="analyst", reason="Falta el precio."),
        call("calculate_quote", price_per_person=1950, people=2, nights=7, extra_per_night=35),
        AIMessage("Total 4390, seña 1317."),
        call("SupervisorDecision", next_agent="planner", reason="Falta el itinerario."),
        call("Itinerary", days=CUSCO_DAYS),
        call("SupervisorDecision", next_agent="FINISH", reason="Cumple la rúbrica."),
    ]


async def test_quote_flow_pauses_for_approval_and_registers_the_booking(rumbo_sur):
    llm = ScriptedChatModel(responses=quote_script())
    rag = FakeRAG([CUSCO_DOC])
    graph = build_quote_graph(llm, max_steps=8, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "conv-1"}}
    context = QuoteContext(agency=rumbo_sur, rag=rag)

    state = await graph.ainvoke({"messages": [HumanMessage("Cusco para 2 con upgrade")]}, config, context=context)

    assert rag.queries == ["paquete Cusco y Machu Picchu"]
    assert state["__interrupt__"][0].value["cost"]["total"] == 4390
    assert state["proposal"].warnings == []

    state = await graph.ainvoke(Command(resume={"approved": True}), config, context=context)
    assert state["booking_status"] == "approved"
    assert llm.calls == len(quote_script())


async def test_rejected_proposal_stays_as_draft(rumbo_sur):
    graph = build_quote_graph(ScriptedChatModel(responses=quote_script()), max_steps=8, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "conv-2"}}
    context = QuoteContext(agency=rumbo_sur, rag=FakeRAG([CUSCO_DOC]))
    await graph.ainvoke({"messages": [HumanMessage("Cusco para 2")]}, config, context=context)

    state = await graph.ainvoke(Command(resume={"approved": False, "note": "El cliente pidió otra fecha"}), config, context=context)

    assert state["booking_status"] == "rejected"
    assert "borrador" in state["messages"][-1].text


async def test_policy_question_finishes_without_proposal(rumbo_sur):
    script = [
        call("SupervisorDecision", next_agent="researcher", reason="Es una pregunta."),
        call("search_documentation", query="política de cancelación"),
        AIMessage("Listo."),
        call("ResearchNotes", found_package=False, answer="Cancelando con más de 30 días se devuelve el 100% menos 50 USD."),
        call("SupervisorDecision", next_agent="FINISH", reason="Pregunta respondida."),
    ]
    graph = build_quote_graph(ScriptedChatModel(responses=script), max_steps=8, checkpointer=InMemorySaver())
    state = await graph.ainvoke(
        {"messages": [HumanMessage("¿Qué pasa si cancelo?")]},
        {"configurable": {"thread_id": "conv-3"}},
        context=QuoteContext(agency=rumbo_sur, rag=FakeRAG([CUSCO_DOC])),
    )
    assert "__interrupt__" not in state
    assert state["proposal"] is None
    assert state["answer"].startswith("Cancelando con más de 30 días")


async def test_step_cap_stops_the_loop(rumbo_sur):
    script = [call("SupervisorDecision", next_agent="researcher", reason="x"), call("search_documentation", query="x"), AIMessage("."), call("ResearchNotes", found_package=False, answer="Nada.")]
    graph = build_quote_graph(ScriptedChatModel(responses=script), max_steps=1, checkpointer=InMemorySaver())
    state = await graph.ainvoke(
        {"messages": [HumanMessage("x")]},
        {"configurable": {"thread_id": "conv-4"}},
        context=QuoteContext(agency=rumbo_sur, rag=FakeRAG([])),
    )
    assert state["step_count"] == 2
    assert state["next_agent"] == "FINISH"


async def test_researcher_over_the_step_limit_continues_with_what_it_found(rumbo_sur):
    from travel_intelligence.agents.specialists import RESEARCH_RECURSION_LIMIT

    searches = [call("search_documentation", query=f"Cusco {i}") for i in range(RESEARCH_RECURSION_LIMIT // 2)]
    script = [call("SupervisorDecision", next_agent="researcher", reason="Faltan datos.")] + searches + [
        call("ResearchNotes", **CUSCO_NOTES),
        call("SupervisorDecision", next_agent="FINISH", reason="Alcanza."),
    ]
    rag = FakeRAG([CUSCO_DOC])
    graph = build_quote_graph(ScriptedChatModel(responses=script), max_steps=8, checkpointer=InMemorySaver())

    state = await graph.ainvoke(
        {"messages": [HumanMessage("Contame del paquete Cusco")]},
        {"configurable": {"thread_id": "conv-limit"}},
        context=QuoteContext(agency=rumbo_sur, rag=rag),
    )

    assert len(rag.queries) >= 5
    assert state["research"].package_name == "Cusco y Machu Picchu"
