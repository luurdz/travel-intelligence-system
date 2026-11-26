import hashlib
import secrets

from redis.asyncio import Redis

from travel_intelligence.agencies.models import AgencyProfile

AGENCY_KEY_PREFIX = "tis:agency:"
API_KEY_PREFIX = "tis:apikey:"


def agency_key(agency_id: str) -> str:
    return f"{AGENCY_KEY_PREFIX}{agency_id}"


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


async def save_agency(redis: Redis, profile: AgencyProfile) -> None:
    await redis.hset(agency_key(profile.agency_id), mapping={"profile": profile.model_dump_json()})


async def get_agency(redis: Redis, agency_id: str) -> AgencyProfile | None:
    data = await redis.hget(agency_key(agency_id), "profile")
    return AgencyProfile.model_validate_json(data) if data else None


async def issue_api_key(redis: Redis, agency_id: str) -> str:
    """Genera una API key nueva para la agencia e invalida la anterior. En Redis solo se guarda el hash."""
    key = agency_key(agency_id)
    if not await redis.exists(key):
        raise ValueError(f"Agency {agency_id} is not registered")
    api_key = f"tis_{secrets.token_urlsafe(32)}"
    new_hash = hash_api_key(api_key)
    old_hash = await redis.hget(key, "api_key_hash")
    async with redis.pipeline(transaction=True) as pipe:
        if old_hash:
            pipe.delete(f"{API_KEY_PREFIX}{old_hash}")
        pipe.set(f"{API_KEY_PREFIX}{new_hash}", agency_id)
        pipe.hset(key, "api_key_hash", new_hash)
        await pipe.execute()
    return api_key


async def resolve_api_key(redis: Redis, api_key: str) -> AgencyProfile | None:
    agency_id = await redis.get(f"{API_KEY_PREFIX}{hash_api_key(api_key)}")
    return await get_agency(redis, agency_id) if agency_id else None
