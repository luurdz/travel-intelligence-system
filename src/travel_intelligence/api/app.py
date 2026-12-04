"""API REST del copiloto. Cada agencia se autentica con su API key en el header X-API-Key."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path as PathParam, Request, Security, status
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from travel_intelligence.agencies.models import AgencyProfile
from travel_intelligence.agencies.registry import resolve_api_key
from travel_intelligence.api.schemas import (
    AgencyOut,
    ApprovalCreate,
    ConversationCreate,
    ConversationMessage,
    ConversationOut,
    HealthOut,
    JobAccepted,
    MessageCreate,
    UiConfig,
)
from travel_intelligence.jobs.checkpointer import open_checkpointer
from travel_intelligence.jobs.models import Conversation, Job, JobStatus
from travel_intelligence.jobs.store import ConversationBusyError, JobStore
from travel_intelligence.logging_config import configure_logging
from travel_intelligence.observability import configure_tracing, resolve_trace_url_template, thread_id_for
from travel_intelligence.redis_client import connect_redis
from travel_intelligence.settings import get_settings

VISIBLE_AGENTS = ("copilot", "approval")
API_VERSION = version("travel-intelligence-system")
STATIC_DIR = Path(__file__).parent / "static"
DEMO_KEYS_FILE = Path(".agency_keys.json")
LOCAL_HOSTS = ("127.0.0.1", "::1", "localhost")
UUID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
ConversationId = Annotated[str, PathParam(pattern=UUID_PATTERN, description="Id de la conversación (UUID)")]
JobId = Annotated[str, PathParam(pattern=UUID_PATTERN, description="Id del job (UUID)")]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings)
    app.state.settings = settings
    app.state.tracing = configure_tracing(settings)
    app.state.trace_url_template = await asyncio.to_thread(resolve_trace_url_template, settings)
    app.state.redis = connect_redis(settings)
    app.state.store = JobStore(app.state.redis, settings.job_ttl_seconds)
    async with open_checkpointer(settings) as checkpointer:
        app.state.checkpointer = checkpointer
        yield
    await app.state.redis.aclose()


app = FastAPI(
    title="Travel Intelligence System",
    description="Copiloto de cotización para agencias de viajes: RAG por agencia, agentes con Supervisor y aprobación del vendedor.",
    version=API_VERSION,
    lifespan=lifespan,
)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="API key de la agencia")


def get_store(request: Request) -> JobStore:
    return request.app.state.store


async def get_agency(request: Request, api_key: Annotated[str | None, Security(api_key_header)]) -> AgencyProfile:
    agency = await resolve_api_key(request.app.state.redis, api_key) if api_key else None
    if agency is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key", headers={"WWW-Authenticate": "API-Key"})
    return agency


Agency = Annotated[AgencyProfile, Depends(get_agency)]
Store = Annotated[JobStore, Depends(get_store)]


async def load_conversation(store: JobStore, agency: AgencyProfile, conversation_id: str) -> Conversation:
    conversation = await store.get_conversation(agency.agency_id, conversation_id)
    if conversation is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Conversation {conversation_id} not found")
    return conversation


async def load_job(store: JobStore, agency: AgencyProfile, job_id: str) -> Job:
    job = await store.get_job(job_id, agency_id=agency.agency_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Job {job_id} not found")
    return job


def to_conversation_message(message: BaseMessage) -> ConversationMessage | None:
    if isinstance(message, HumanMessage):
        return ConversationMessage(role="seller", text=message.text)
    if isinstance(message, AIMessage) and message.text:
        role = "copilot" if message.name in VISIBLE_AGENTS else "agent"
        return ConversationMessage(role=role, name=message.name, text=message.text)
    return None


@app.get("/health", response_model=HealthOut, tags=["system"])
async def health(request: Request) -> HealthOut:
    try:
        redis_ok = bool(await request.app.state.redis.ping())
        worker_ok = await request.app.state.store.worker_alive()
    except Exception:
        redis_ok = worker_ok = False
    return HealthOut(
        status="ok" if redis_ok and worker_ok else "degraded",
        redis=redis_ok,
        worker=worker_ok,
        tracing=request.app.state.tracing,
        version=API_VERSION,
    )


@app.get("/", include_in_schema=False)
async def screen() -> FileResponse:
    """Pantalla web del copiloto para el vendedor."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/ui/config", response_model=UiConfig, tags=["system"])
async def ui_config(request: Request) -> UiConfig:
    """Configuración de la pantalla. Las keys locales solo se entregan con DEMO_LOCAL_KEYS=true y a pedidos desde la misma máquina."""
    settings = getattr(request.app.state, "settings", None)
    demo_keys = None
    is_local = request.client is not None and request.client.host in LOCAL_HOSTS
    if settings is not None and settings.demo_local_keys and is_local and DEMO_KEYS_FILE.exists():
        demo_keys = json.loads(await asyncio.to_thread(DEMO_KEYS_FILE.read_text, encoding="utf-8"))
    pricing = (
        {
            "llm_model": settings.llm_model,
            "llm_input_price_per_mtok": settings.llm_input_price_per_mtok,
            "llm_output_price_per_mtok": settings.llm_output_price_per_mtok,
        }
        if settings is not None
        else {}
    )
    return UiConfig(demo_keys=demo_keys, trace_url_template=getattr(request.app.state, "trace_url_template", None), **pricing)


@app.get("/v1/agency", response_model=AgencyOut, tags=["agency"])
async def current_agency(agency: Agency) -> AgencyOut:
    return AgencyOut(**agency.model_dump())


@app.post("/v1/conversations", status_code=status.HTTP_201_CREATED, response_model=ConversationOut, tags=["conversations"])
async def create_conversation(body: ConversationCreate, agency: Agency, store: Store) -> ConversationOut:
    conversation = await store.create_conversation(agency.agency_id, body.client_reference)
    return ConversationOut(**conversation.model_dump())


@app.get("/v1/conversations", response_model=list[ConversationOut], tags=["conversations"])
async def list_conversations(agency: Agency, store: Store) -> list[ConversationOut]:
    """Conversaciones de la agencia, de la más nueva a la más vieja (sin mensajes)."""
    return [ConversationOut(**c.model_dump()) for c in await store.list_conversations(agency.agency_id)]


@app.get("/v1/conversations/{conversation_id}/jobs", response_model=list[Job], tags=["conversations"])
async def list_conversation_jobs(conversation_id: ConversationId, agency: Agency, store: Store) -> list[Job]:
    """Un job por pedido del vendedor, en orden, con su propuesta, decisión y uso."""
    return await store.list_jobs(await load_conversation(store, agency, conversation_id))


@app.get("/v1/conversations/{conversation_id}", response_model=ConversationOut, tags=["conversations"])
async def get_conversation(
    conversation_id: ConversationId, request: Request, agency: Agency, store: Store, include_agents: bool = False
) -> ConversationOut:
    """Historial de la conversación, leído del checkpoint de LangGraph en Redis."""
    conversation = await load_conversation(store, agency, conversation_id)
    config = {"configurable": {"thread_id": thread_id_for(agency.agency_id, conversation_id), "checkpoint_ns": ""}}
    checkpoint = await request.app.state.checkpointer.aget_tuple(config)
    raw_messages = checkpoint.checkpoint["channel_values"].get("messages", []) if checkpoint else []
    messages = [m for m in map(to_conversation_message, raw_messages) if m and (include_agents or m.role != "agent")]
    return ConversationOut(**conversation.model_dump(), messages=messages)


@app.post(
    "/v1/conversations/{conversation_id}/messages",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobAccepted,
    tags=["conversations"],
    responses={409: {"description": "La conversación tiene un pedido trabajando"}},
)
async def send_message(conversation_id: ConversationId, body: MessageCreate, agency: Agency, store: Store) -> JobAccepted:
    """Encola el pedido y responde enseguida con el job_id. El resultado se consulta en GET /v1/jobs/{job_id}.

    Si la conversación tiene una propuesta esperando aprobación, queda como borrador y se procesa el pedido nuevo.
    """
    conversation = await load_conversation(store, agency, conversation_id)
    try:
        job = await store.submit_message(conversation, body.text)
    except ConversationBusyError as e:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Conversation has an unfinished job: {e}") from e
    return JobAccepted(job_id=job.job_id, conversation_id=conversation_id, status=job.status)


@app.get("/v1/jobs/{job_id}", response_model=Job, tags=["jobs"])
async def get_job(job_id: JobId, agency: Agency, store: Store) -> Job:
    return await load_job(store, agency, job_id)


@app.post(
    "/v1/jobs/{job_id}/approval",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobAccepted,
    tags=["jobs"],
    responses={409: {"description": "El job no está esperando aprobación"}},
)
async def approve_job(job_id: JobId, body: ApprovalCreate, agency: Agency, store: Store) -> JobAccepted:
    """Decisión del vendedor sobre la propuesta: enviarla y registrar la reserva, o dejarla como borrador."""
    job = await load_job(store, agency, job_id)
    if not await store.enqueue_resume(job, body.approved, body.note):
        raise HTTPException(status.HTTP_409_CONFLICT, f"Job {job_id} is {job.status}, not waiting for approval")
    return JobAccepted(job_id=job_id, conversation_id=job.conversation_id, status=JobStatus.PENDING)
