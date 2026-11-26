import pytest
from fakeredis import FakeAsyncRedis
from langgraph.checkpoint.memory import InMemorySaver

from tests.fakes import FakeRAG, ScriptedChatModel
from tests.test_agents import CUSCO_DOC, CUSCO_DAYS, CUSCO_NOTES, quote_script
from travel_intelligence.agencies.registry import save_agency
from travel_intelligence.agents.graph import build_quote_graph
from travel_intelligence.agents.schemas import Itinerary, ResearchNotes
from travel_intelligence.agents.tools import QuoteInput, compute_quote
from travel_intelligence.jobs.checkpointer import build_serializer
from travel_intelligence.jobs.models import JobStatus
from travel_intelligence.jobs.store import ConversationBusyError, JobStore
from travel_intelligence.jobs.worker import Worker

TTL = 3600


class FakeRAGRegistry:
    def __init__(self, rag: FakeRAG):
        self.rag = rag

    async def get(self, agency) -> FakeRAG:
        return self.rag


class FakeSettings:
    max_concurrent_jobs = 5
    prompt_version = "test"
    llm_model = "scripted"
    llm_input_price_per_mtok = 1.0
    llm_output_price_per_mtok = 2.0


@pytest.fixture
def redis():
    return FakeAsyncRedis(decode_responses=True)


async def test_conversation_belongs_to_its_agency(redis):
    store = JobStore(redis, TTL)
    conversation = await store.create_conversation("rumbo-sur", "Cliente 123")

    assert await store.get_conversation("rumbo-sur", conversation.conversation_id) == conversation
    assert await store.get_conversation("andes-travel", conversation.conversation_id) is None


async def test_message_creates_a_pending_job_in_the_queue(redis):
    store = JobStore(redis, TTL)
    conversation = await store.create_conversation("rumbo-sur", None)

    job = await store.submit_message(conversation, "Cusco para 2")

    assert (await store.get_job(job.job_id)).status == JobStatus.PENDING
    assert (await store.next_message(timeout=1)).job_id == job.job_id
    assert await store.get_job(job.job_id, agency_id="andes-travel") is None


async def test_conversation_accepts_one_active_job_at_a_time(redis):
    store = JobStore(redis, TTL)
    conversation = await store.create_conversation("rumbo-sur", None)
    job = await store.submit_message(conversation, "Cusco para 2")

    with pytest.raises(ConversationBusyError):
        await store.submit_message(conversation, "Ahora somos 3")

    await store.update_job(job, JobStatus.DONE)
    await store.submit_message(conversation, "Ahora somos 3")


async def test_only_one_approval_per_waiting_job(redis):
    store = JobStore(redis, TTL)
    job = await store.submit_message(await store.create_conversation("rumbo-sur", None), "Cusco")
    assert not await store.enqueue_resume(job, True, None)  # still PENDING

    job = await store.update_job(job, JobStatus.WAITING_APPROVAL)
    assert await store.enqueue_resume(job, True, None)
    assert not await store.enqueue_resume(job, False, None)


def test_checkpoint_serializer_restores_state_models(rumbo_sur):
    serde = build_serializer()
    values = [
        ResearchNotes(**CUSCO_NOTES),
        compute_quote(QuoteInput(price_per_person=1950, people=2, nights=7), rumbo_sur),
        Itinerary(days=CUSCO_DAYS),
    ]
    for value in values:
        assert serde.loads_typed(serde.dumps_typed(value)) == value


async def test_worker_runs_the_quote_until_approval_and_then_finishes(redis, rumbo_sur):
    await save_agency(redis, rumbo_sur)
    store = JobStore(redis, TTL)
    graph = build_quote_graph(ScriptedChatModel(responses=quote_script()), max_steps=8, checkpointer=InMemorySaver())
    worker = Worker(graph, store, FakeRAGRegistry(FakeRAG([CUSCO_DOC])), FakeSettings())
    conversation = await store.create_conversation("rumbo-sur", None)
    job = await store.submit_message(conversation, "Cusco para 2 con upgrade")

    await worker.handle(await store.next_message(timeout=1))
    job = await store.get_job(job.job_id)
    assert job.status == JobStatus.WAITING_APPROVAL
    assert job.approval_request.cost.total == 4390
    assert job.usage.llm_calls == len(quote_script())

    await store.enqueue_resume(job, True, "Enviar hoy")
    await worker.handle(await store.next_message(timeout=1))
    job = await store.get_job(job.job_id)
    assert job.status == JobStatus.DONE
    assert job.result.booking_status == "approved"
    assert job.result.sources == ["paquetes_y_destinos.md"]
    assert job.usage.llm_calls == len(quote_script())  # the resume only runs the approval node, no LLM call
    assert await store.get_conversation("rumbo-sur", conversation.conversation_id)


async def test_worker_marks_the_job_failed_when_the_graph_raises(redis, rumbo_sur):
    await save_agency(redis, rumbo_sur)
    store = JobStore(redis, TTL)
    graph = build_quote_graph(ScriptedChatModel(responses=[]), max_steps=8, checkpointer=InMemorySaver())
    worker = Worker(graph, store, FakeRAGRegistry(FakeRAG([])), FakeSettings())
    conversation = await store.create_conversation("rumbo-sur", None)
    job = await store.submit_message(conversation, "Cusco")

    await worker.handle(await store.next_message(timeout=1))

    job = await store.get_job(job.job_id)
    assert job.status == JobStatus.FAILED
    assert "AssertionError" in job.error
    await store.submit_message(conversation, "Otra consulta")  # a failed job frees the conversation


def test_usage_adds_tokens_cost_and_processing_time_across_runs():
    from travel_intelligence.jobs.models import Usage

    total = Usage(llm_calls=10, input_tokens=1000, output_tokens=100, cost_usd=0.0005, processing_seconds=80.04) + Usage(
        llm_calls=2, input_tokens=200, output_tokens=20, cost_usd=0.0001, processing_seconds=1.0
    )
    assert total == Usage(llm_calls=12, input_tokens=1200, output_tokens=120, cost_usd=0.0006, processing_seconds=81.0)


def test_cost_is_estimated_with_the_configured_paid_prices():
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    from travel_intelligence.observability import CountingUsageHandler, usage_from_handler

    class Prices:
        llm_input_price_per_mtok = 0.30
        llm_output_price_per_mtok = 2.50

    handler = CountingUsageHandler()
    message = AIMessage("ok", usage_metadata={"input_tokens": 19343, "output_tokens": 1809, "total_tokens": 21152}, response_metadata={"model_name": "m"})
    handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))

    usage = usage_from_handler(handler, Prices(), handler.llm_calls, processing_seconds=12.34)

    assert (usage.llm_calls, usage.input_tokens, usage.output_tokens) == (1, 19343, 1809)
    assert usage.cost_usd == round((19343 * 0.30 + 1809 * 2.50) / 1_000_000, 6)
    assert usage.processing_seconds == 12.3
