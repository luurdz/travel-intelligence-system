"""Worker: toma jobs de la cola de Redis y los corre en el grafo, hasta MAX_CONCURRENT_JOBS a la vez."""

import asyncio
import logging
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
from travel_intelligence.jobs.store import JobStore
from travel_intelligence.llm import build_chat_model, build_embeddings
from travel_intelligence.logging_config import configure_logging
from travel_intelligence.observability import CountingUsageHandler, build_run_config, configure_tracing, usage_from_handler
from travel_intelligence.rag.index import connect_pinecone, open_index
from travel_intelligence.rag.system import AgencyRAGRegistry
from travel_intelligence.redis_client import connect_redis
from travel_intelligence.settings import Settings, get_settings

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
        usage_handler = CountingUsageHandler()
        started = time.monotonic()
        try:
            job = await self.store.update_job(job, JobStatus.RUNNING)
            agency = await get_agency(self.store.redis, job.agency_id)
            if agency is None:
                raise LookupError(f"Agency {job.agency_id} is not registered")
            context = QuoteContext(agency=agency, rag=await self.rags.get(agency))
            if message.action == "resume":
                graph_input = Command(resume={"approved": message.approved, "note": message.note})
            else:
                graph_input = {"messages": [HumanMessage(job.message)]}
            run_id = uuid.uuid4()
            job = await self.store.update_job(job, JobStatus.RUNNING, trace_run_ids=[*job.trace_run_ids, str(run_id)])
            config = build_run_config(job, self.settings, usage_handler, message.action, run_id)

            state = await self.graph.ainvoke(graph_input, config, context=context)

            usage = job.usage + usage_from_handler(usage_handler, self.settings, usage_handler.llm_calls, time.monotonic() - started)
            if "__interrupt__" in state:
                await self.store.update_job(job, JobStatus.WAITING_APPROVAL, approval_request=state["proposal"], usage=usage)
                logger.info("Job %s waiting for approval", job.job_id)
            else:
                await self.store.update_job(job, JobStatus.DONE, result=summarize_result(state), usage=usage)
                logger.info("Job %s done in %d LLM calls", job.job_id, usage.llm_calls)
        except Exception as e:
            logger.exception("Job %s failed", job.job_id)
            usage = job.usage + usage_from_handler(usage_handler, self.settings, usage_handler.llm_calls, time.monotonic() - started)
            await self.store.update_job(job, JobStatus.FAILED, error=f"{type(e).__name__}: {e}", usage=usage)

    async def run(self) -> None:
        slots = asyncio.Semaphore(self.settings.max_concurrent_jobs)
        running: set[asyncio.Task] = set()

        async def process(message: QueueMessage) -> None:
            try:
                await self.handle(message)
            finally:
                slots.release()

        logger.info("Worker ready, up to %d jobs at a time", self.settings.max_concurrent_jobs)
        while True:
            await slots.acquire()
            message = await self.store.next_message()
            if message is None:
                slots.release()
                continue
            task = asyncio.create_task(process(message))
            running.add(task)
            task.add_done_callback(running.discard)


async def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    configure_tracing(settings)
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
    asyncio.run(main())
