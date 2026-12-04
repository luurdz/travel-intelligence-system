import asyncio

import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from tests.fakes import FakeRAG, ScriptedChatModel, call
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
    _, message = await store.next_message(timeout=1)
    assert message.job_id == job.job_id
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

    await worker.handle((await store.next_message(timeout=1))[1])
    job = await store.get_job(job.job_id)
    assert job.status == JobStatus.WAITING_APPROVAL
    assert job.approval_request.cost.total == 4390
    assert job.usage.llm_calls == len(quote_script())

    await store.enqueue_resume(job, True, "Enviar hoy")
    await worker.handle((await store.next_message(timeout=1))[1])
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

    await worker.handle((await store.next_message(timeout=1))[1])

    job = await store.get_job(job.job_id)
    assert job.status == JobStatus.FAILED
    assert "AssertionError" in job.error and "log" in job.error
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


async def test_message_stays_in_processing_until_ack(redis):
    from travel_intelligence.jobs.store import PROCESSING_KEY

    store = JobStore(redis, TTL)
    await store.submit_message(await store.create_conversation("rumbo-sur", None), "Cusco")

    payload, _ = await store.next_message(timeout=1)
    assert await redis.lrange(PROCESSING_KEY, 0, -1) == [payload]

    await store.ack(payload)
    assert await redis.lrange(PROCESSING_KEY, 0, -1) == []


async def test_invalid_queue_message_goes_to_the_dead_letter_list(redis):
    from travel_intelligence.jobs.store import DEAD_LETTER_KEY, PROCESSING_KEY, QUEUE_KEY

    store = JobStore(redis, TTL)
    await redis.lpush(QUEUE_KEY, '{"action": "explode"}')

    assert await store.next_message(timeout=1) is None
    assert await redis.lrange(DEAD_LETTER_KEY, 0, -1) == ['{"action": "explode"}']
    assert await redis.lrange(PROCESSING_KEY, 0, -1) == []


async def test_startup_recovery_fails_interrupted_jobs_and_frees_the_conversation(redis):
    store = JobStore(redis, TTL)
    conversation = await store.create_conversation("rumbo-sur", None)
    job = await store.submit_message(conversation, "Cusco")
    _, message = await store.next_message(timeout=1)
    await store.update_job(job, JobStatus.RUNNING)  # the worker died here, before ack

    assert await store.recover_interrupted() == 1

    job = await store.get_job(job.job_id)
    assert job.status == JobStatus.FAILED
    assert "reinicio" in job.error
    await store.submit_message(conversation, "Otra vez Cusco")  # no 409


async def test_new_message_supersedes_a_proposal_waiting_for_approval(redis):
    store = JobStore(redis, TTL)
    conversation = await store.create_conversation("rumbo-sur", None)
    first = await store.submit_message(conversation, "Cusco para 2")
    await store.next_message(timeout=1)
    first = await store.update_job(first, JobStatus.WAITING_APPROVAL)

    second = await store.submit_message(conversation, "Ahora son 3")

    _, message = await store.next_message(timeout=1)
    assert message.supersedes == first.job_id
    assert not await store.enqueue_resume(first, True, None)  # the seller can no longer approve the old one
    assert (await store.get_conversation("rumbo-sur", conversation.conversation_id)).active_job_id == second.job_id


async def test_finishing_a_superseded_job_keeps_the_new_job_active(redis):
    store = JobStore(redis, TTL)
    conversation = await store.create_conversation("rumbo-sur", None)
    first = await store.submit_message(conversation, "Cusco para 2")
    first = await store.update_job(first, JobStatus.WAITING_APPROVAL)
    second = await store.submit_message(conversation, "Ahora son 3")

    await store.update_job(first, JobStatus.DONE)

    assert (await store.get_conversation("rumbo-sur", conversation.conversation_id)).active_job_id == second.job_id


async def test_worker_rejects_the_old_proposal_then_quotes_the_new_message(redis, rumbo_sur):
    await save_agency(redis, rumbo_sur)
    store = JobStore(redis, TTL)
    script = quote_script() + [
        call("SupervisorDecision", next_agent="analyst", reason="Cambió la cantidad de pasajeros."),
        call("calculate_quote", price_per_person=1950, people=3, nights=7, extra_per_night=35),
        AIMessage("Total recalculado."),
        call("SupervisorDecision", next_agent="FINISH", reason="Listo."),
    ]
    graph = build_quote_graph(ScriptedChatModel(responses=script), max_steps=8, checkpointer=InMemorySaver())
    worker = Worker(graph, store, FakeRAGRegistry(FakeRAG([CUSCO_DOC])), FakeSettings())
    conversation = await store.create_conversation("rumbo-sur", None)
    first = await store.submit_message(conversation, "Cusco para 2 con upgrade")
    await worker.handle((await store.next_message(timeout=1))[1])

    second = await store.submit_message(conversation, "Ahora son 3")
    await worker.handle((await store.next_message(timeout=1))[1])

    first, second = await store.get_job(first.job_id), await store.get_job(second.job_id)
    assert (first.status, first.result.booking_status, first.approval_note) == (JobStatus.DONE, "rejected", "Reemplazada por un nuevo mensaje del vendedor.")
    assert second.status == JobStatus.WAITING_APPROVAL
    assert second.approval_request.cost.total == 6585


async def test_heartbeat_marks_the_worker_alive(redis):
    store = JobStore(redis, TTL)
    assert not await store.worker_alive()
    await store.beat(30)
    assert await store.worker_alive()


async def test_shutdown_during_a_job_marks_it_failed(redis, rumbo_sur):
    await save_agency(redis, rumbo_sur)
    store = JobStore(redis, TTL)
    worker = Worker(build_quote_graph(ScriptedChatModel(responses=[]), max_steps=8), store, FakeRAGRegistry(FakeRAG([])), FakeSettings())

    async def never_ends(*args, **kwargs):
        await asyncio.sleep(60)

    worker.graph = type("SlowGraph", (), {"ainvoke": staticmethod(never_ends)})()
    job = await store.submit_message(await store.create_conversation("rumbo-sur", None), "Cusco")
    task = asyncio.create_task(worker.handle((await store.next_message(timeout=1))[1]))
    await asyncio.sleep(0.2)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    job = await store.get_job(job.job_id)
    assert job.status == JobStatus.FAILED
    assert "reinicio" in job.error


async def test_worker_loop_survives_queue_errors(redis):
    store = JobStore(redis, TTL)
    calls = 0

    async def flaky_next_message(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("Redis is down")
        await asyncio.sleep(0.05)
        return None

    store.next_message = flaky_next_message
    worker = Worker(graph=None, store=store, rags=None, settings=FakeSettings())
    task = asyncio.create_task(worker.run())
    await asyncio.sleep(1.5)

    assert not task.done()  # still running after the error
    assert calls >= 2
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
