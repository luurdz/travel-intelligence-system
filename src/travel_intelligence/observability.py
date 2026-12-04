"""Trazas en LangSmith y medición de tokens y costo por job."""

import logging
import os
import uuid

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables import RunnableConfig

from travel_intelligence.jobs.models import Job, Usage
from travel_intelligence.settings import Settings

logger = logging.getLogger(__name__)


def configure_tracing(settings: Settings) -> bool:
    """LangChain lee la configuración de LangSmith de os.environ: se copia ahí desde los settings validados."""
    enabled = settings.langsmith_tracing and settings.langsmith_api_key is not None
    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
    if enabled:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        logger.info("LangSmith tracing ON, project=%s", settings.langsmith_project)
    else:
        logger.warning("LangSmith tracing OFF: set LANGSMITH_TRACING=true and LANGSMITH_API_KEY")
    return enabled


def thread_id_for(agency_id: str, conversation_id: str) -> str:
    """Hilo del checkpointer: una conversación de una agencia. Dos agencias nunca comparten hilo."""
    return f"{agency_id}:{conversation_id}"


def thread_id(job: Job) -> str:
    return thread_id_for(job.agency_id, job.conversation_id)


def build_run_config(
    job: Job, settings: Settings, usage_handler: UsageMetadataCallbackHandler, action: str, run_id: uuid.UUID
) -> RunnableConfig:
    return {
        "configurable": {"thread_id": thread_id(job)},
        "run_id": run_id,
        "callbacks": [usage_handler],
        "run_name": f"quote-{job.agency_id}-{job.job_id[:8]}",
        "tags": [f"agency:{job.agency_id}", f"prompt:{settings.prompt_version}", f"action:{action}"],
        "metadata": {
            "job_id": job.job_id,
            "agency_id": job.agency_id,
            "conversation_id": job.conversation_id,
            "prompt_version": settings.prompt_version,
            "llm_model": settings.llm_model,
        },
    }


def resolve_trace_url_template(settings: Settings) -> str | None:
    """URL de una traza en LangSmith con {run_id} para completar. Llama a la API de LangSmith: usar al arrancar."""
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        return None
    from langsmith import Client

    try:
        client = Client(api_key=settings.langsmith_api_key.get_secret_value())
        project = client.read_project(project_name=settings.langsmith_project)
        return f"{client._host_url}/o/{project.tenant_id}/projects/p/{project.id}/r/{{run_id}}?poll=true"
    except Exception as e:
        logger.warning("Could not resolve the LangSmith project URL: %s", e)
        return None


def usage_from_handler(
    handler: UsageMetadataCallbackHandler, settings: Settings, llm_calls: int, processing_seconds: float = 0.0
) -> Usage:
    input_tokens = sum(u.get("input_tokens", 0) for u in handler.usage_metadata.values())
    output_tokens = sum(u.get("output_tokens", 0) for u in handler.usage_metadata.values())
    cost = (input_tokens * settings.llm_input_price_per_mtok + output_tokens * settings.llm_output_price_per_mtok) / 1_000_000
    return Usage(
        llm_calls=llm_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=round(cost, 6),
        processing_seconds=round(processing_seconds, 1),
    )


class CountingUsageHandler(UsageMetadataCallbackHandler):
    """Suma tokens como UsageMetadataCallbackHandler y además cuenta las llamadas al LLM."""

    def __init__(self) -> None:
        super().__init__()
        self.llm_calls = 0

    def on_llm_end(self, response, **kwargs) -> None:
        self.llm_calls += 1
        super().on_llm_end(response, **kwargs)
