from redis.asyncio import Redis

from travel_intelligence.settings import Settings

# Longer than the blocking wait of the job queue: redis-py closes idle reads after 5 s by default.
SOCKET_TIMEOUT_SECONDS = 30


def connect_redis(settings: Settings) -> Redis:
    return Redis.from_url(
        settings.redis_url.get_secret_value(), decode_responses=True, socket_timeout=SOCKET_TIMEOUT_SECONDS
    )
