from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.checkpoint.redis.jsonplus_redis import JsonPlusRedisSerializer

from travel_intelligence.settings import Settings

STATE_MODULE = "travel_intelligence.agents.schemas"
STATE_CLASSES = ("ResearchNotes", "CostEstimate", "Itinerary", "ItineraryDay", "QualityIssue", "Proposal")


def build_serializer() -> JsonPlusRedisSerializer:
    """Serializador que solo reconstruye las clases Pydantic del estado del grafo."""
    return JsonPlusRedisSerializer(
        allowed_json_modules=[(*STATE_MODULE.split("."), name) for name in STATE_CLASSES],
        allowed_msgpack_modules=[(STATE_MODULE, name) for name in STATE_CLASSES],
    )


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[AsyncRedisSaver]:
    """Checkpointer en Redis: las conversaciones sobreviven a reinicios de la API y del worker."""
    ttl = {"default_ttl": settings.job_ttl_seconds // 60, "refresh_on_read": True}
    async with AsyncRedisSaver.from_conn_string(settings.redis_url.get_secret_value(), ttl=ttl) as saver:
        saver.serde = build_serializer()
        await saver.asetup()
        yield saver
