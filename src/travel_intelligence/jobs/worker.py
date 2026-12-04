"""Worker: toma jobs de la cola de Redis y los corre en el grafo, hasta MAX_CONCURRENT_JOBS a la vez."""

import asyncio
import contextlib
import logging
import signal
import time
import uuid
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from travel_intelligence.agencies.registry import get_agency
from travel_intelligence.agents.graph import build_quote_graph
from travel_intelligence.agents.state import QuoteContext
from travel_intelligence.jobs.checkpointer import open_checkpointer
from travel_intelligence.jobs.models import Job, JobResult, JobStatus, QueueMessage
from travel_intelligence.jobs.store import INTERRUPTED_ERROR, SUPERSEDED_NOTE, JobStore
from travel_intelligence.llm import build_chat_model, build_embeddings
from travel_intelligence.logging_config import configure_logging
from travel_intelligence.observability import CountingUsageHandler, build_run_config, configure_tracing, usage_from_handler
from travel_intelligence.rag.index import connect_pinecone, open_index
from travel_intelligence.rag.system import AgencyRAGRegistry
from travel_intelligence.redis_client import connect_redis
from travel_intelligence.settings import Settings, get_settings

HEARTBEAT_SECONDS = 10
HEARTBEAT_TTL_SECONDS = 30
MAX_BACKOFF_SECONDS = 30

logger = logging.getLogger(__name__)


def summarize_result(state: dict[str, Any]) -> JobResult:
    research = state.get("research")
    return JobResult(
        answer=state.get("answer"),
        proposal=state.get("proposal"),
        booking_status=state.get("booking_status"),
        sources=research.sources if research else [],
        supervisor_steps=state.get("step_count", 0),
    )


class Worker:
    def __init__(self, graph: CompiledStateGraph, store: JobStore, rags: AgencyRAGRegistry, settings: Settings):
        self.graph = graph
        self.store = store
        self.rags = rags
        self.settings = settings

    async def handle(self, message: QueueMessage) -> None:
        job = await self.store.get_job(message.job_id)
        if job is None:
            logger.warning("Job %s not found, message discarded", message.job_id)
            return
        if message.action == "resume":
            await self.execute(job, Command(resume={"approved": message.approved, "note": message.note}), "resume")
            return
        if message.supersedes:
            previous = await self.store.get_job(message.supersedes)
            if previous is not None and previous.status not in (JobStatus.DONE, JobStatus.FAILED):
                closed = await self.execute(previous, Command(resume={"approved": False, "note": SUPERSEDED_NOTE}), "resume")
                if not closed:
                    await self.store.update_job(job, JobStatus.FAILED, error="No se pudo cerrar la propuesta anterior.")
                    return
        await self.execute(job, {"messages": [HumanMessage(job.message)]}, "run")

    async def execute(self, job: Job, graph_input: Any, action: str) -> bool:
        """Corre una ejecución del grafo para el job y guarda su estado. Devuelve False si falló."""
        usage_handler = CountingUsageHandler()
        started = time.monotonic()

        def usage():
            return job.usage + usage_from_handler(usage_handler, self.settings, usage_handler.llm_calls, time.monotonic() - started)

        try:
            agency = await get_agency(self.store.redis, job.agency_id)
            if agency is None:
                raise LookupError(f"Agency {job.agency_id} is not registered")
            context = QuoteContext(agency=agency, rag=await self.rags.get(agency))
            run_id = uuid.uuid4()
            job = await self.store.update_job(job, JobStatus.RUNNING, trace_run_ids=[*job.trace_run_ids, str(run_id)])
            config = build_run_config(job, self.settings, usage_handler, action, run_id)

            state = await self.graph.ainvoke(graph_input, config, context=context)

            if "__interrupt__" in state:
                await self.store.update_job(job, JobStatus.WAITING_APPROVAL, approval_request=state["proposal"], usage=usage())
                logger.info("Job %s waiting for approval", job.job_id)
            else:
                await self.store.update_job(job, JobStatus.DONE, result=summarize_result(state), usage=usage())
                logger.info("Job %s done in %d LLM calls", job.job_id, usage_handler.llm_calls)
            return True
        except asyncio.CancelledError:
            logger.warning("Job %s interrupted by shutdown", job.job_id)
            await asyncio.shield(self.store.update_job(job, JobStatus.FAILED, error=INTERRUPTED_ERROR, usage=usage()))
            raise
        except Exception as e:
            logger.exception("Job %s failed", job.job_id)
            error = f"Error al procesar el pedido ({type(e).__name__}). El detalle está en el log del worker."
            await self.store.update_job(job, JobStatus.FAILED, error=error, usage=usage())
            return False

    async def heartbeat(self) -> None:
        while True:
            try:
                await self.store.beat(HEARTBEAT_TTL_SECONDS)
            except Exception as e:
                logger.warning("Heartbeat failed: %s", e)
            await asyncio.sleep(HEARTBEAT_SECONDS)

    async def run(self) -> None:
        recovered = await self.store.recover_interrupted()
        if recovered:
            logger.warning("%d interrupted job(s) marked as FAILED", recovered)
        slots = asyncio.Semaphore(self.settings.max_concurrent_jobs)
        running: set[asyncio.Task] = set()
        heartbeat = asyncio.create_task(self.heartbeat())

        async def process(payload: str, message: QueueMessage) -> None:
            try:
                await self.handle(message)
                await self.store.ack(payload)
            finally:
                slots.release()

        logger.info("Worker ready, up to %d jobs at a time", self.settings.max_concurrent_jobs)
        backoff = 1
        try:
            while True:
                await slots.acquire()
                try:
                    item = await self.store.next_message()
                    backoff = 1
                except Exception as e:
                    slots.release()
                    logger.error("Could not read the queue (%s), retrying in %d s", e, backoff)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, MAX_BACKOFF_SECONDS)
                    continue
                if item is None:
                    slots.release()
                    continue
                task = asyncio.create_task(process(*item))
                running.add(task)
                task.add_done_callback(running.discard)
        finally:
            heartbeat.cancel()
            for task in running:
                task.cancel()
            await asyncio.gather(heartbeat, *running, return_exceptions=True)


def stop_on_sigterm(task: asyncio.Task) -> None:
    """SIGTERM (por ejemplo, el trap de run.sh) cancela el worker igual que Ctrl+C: los jobs en curso quedan FAILED."""
    loop = asyncio.get_running_loop()
    with contextlib.suppress(NotImplementedError, AttributeError, ValueError):
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
        return
    with contextlib.suppress(AttributeError, ValueError):
        signal.signal(signal.SIGTERM, lambda *_: loop.call_soon_threadsafe(task.cancel))


async def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    configure_tracing(settings)
    stop_on_sigterm(asyncio.current_task())
    redis = connect_redis(settings)
    pc = connect_pinecone(settings)
    index = await open_index(pc, settings)
    try:
        rags = AgencyRAGRegistry(index, build_embeddings(settings), settings)
        async with open_checkpointer(settings) as checkpointer:
            graph = build_quote_graph(build_chat_model(settings), settings.supervisor_max_steps, checkpointer)
            await Worker(graph, JobStore(redis, settings.job_ttl_seconds), rags, settings).run()
    finally:
        await index.close()
        await pc.close()
        await redis.aclose()


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
