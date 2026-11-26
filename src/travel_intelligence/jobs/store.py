"""Estado de conversaciones y jobs en Redis, y la cola que consume el worker."""

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from redis.asyncio import Redis

from travel_intelligence.jobs.models import Conversation, FINAL_STATUSES, Job, JobStatus, QueueMessage

QUEUE_KEY = "tis:queue"
JOB_KEY_PREFIX = "tis:job:"
CONVERSATION_KEY_PREFIX = "tis:conversation:"
QUEUE_WAIT_SECONDS = 5
JSON_FIELDS = ("approval_request", "result", "usage")


def job_key(job_id: str) -> str:
    return f"{JOB_KEY_PREFIX}{job_id}"


def conversation_key(conversation_id: str) -> str:
    return f"{CONVERSATION_KEY_PREFIX}{conversation_id}"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ConversationBusyError(Exception):
    """La conversación ya tiene un job sin terminar."""


class JobStore:
    def __init__(self, redis: Redis, ttl_seconds: int):
        self.redis = redis
        self.ttl = ttl_seconds

    # Conversations

    async def create_conversation(self, agency_id: str, client_reference: str | None) -> Conversation:
        conversation = Conversation(
            conversation_id=str(uuid.uuid4()), agency_id=agency_id, client_reference=client_reference, created_at=now()
        )
        key = conversation_key(conversation.conversation_id)
        await self.redis.hset(key, mapping=conversation.model_dump(exclude_none=True))
        await self.redis.expire(key, self.ttl)
        return conversation

    async def get_conversation(self, agency_id: str, conversation_id: str) -> Conversation | None:
        data = await self.redis.hgetall(conversation_key(conversation_id))
        if not data or data["agency_id"] != agency_id:
            return None
        return Conversation(**data)

    # Jobs

    async def submit_message(self, conversation: Conversation, message: str) -> Job:
        """Crea el job y lo encola. Falla si la conversación ya tiene un job sin terminar."""
        job_id = str(uuid.uuid4())
        conv_key = conversation_key(conversation.conversation_id)
        if not await self.redis.hsetnx(conv_key, "active_job_id", job_id):
            raise ConversationBusyError(await self.redis.hget(conv_key, "active_job_id"))
        timestamp = now()
        job = Job(
            job_id=job_id,
            agency_id=conversation.agency_id,
            conversation_id=conversation.conversation_id,
            status=JobStatus.PENDING,
            message=message,
            created_at=timestamp,
            updated_at=timestamp,
        )
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(job_key(job_id), mapping=self._serialize(job))
            pipe.expire(job_key(job_id), self.ttl)
            pipe.expire(conv_key, self.ttl)
            pipe.lpush(QUEUE_KEY, QueueMessage(job_id=job_id, action="run").model_dump_json())
            await pipe.execute()
        return job

    async def get_job(self, job_id: str, agency_id: str | None = None) -> Job | None:
        data = await self.redis.hgetall(job_key(job_id))
        if not data or (agency_id is not None and data["agency_id"] != agency_id):
            return None
        for field in JSON_FIELDS:
            if field in data:
                data[field] = json.loads(data[field])
        return Job.model_validate(data)

    async def update_job(self, job: Job, status: JobStatus, **fields: Any) -> Job:
        updated = job.model_copy(update={"status": status, "updated_at": now(), **fields})
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(job_key(job.job_id), mapping=self._serialize(updated))
            pipe.expire(job_key(job.job_id), self.ttl)
            if status in FINAL_STATUSES:
                pipe.hdel(conversation_key(job.conversation_id), "active_job_id")
            await pipe.execute()
        return updated

    async def enqueue_resume(self, job: Job, approved: bool, note: str | None) -> bool:
        """Encola la decisión del vendedor. Solo se acepta una decisión por job en espera."""
        key = job_key(job.job_id)
        if await self.redis.hget(key, "status") != JobStatus.WAITING_APPROVAL:
            return False
        if not await self.redis.hsetnx(key, "approved", str(approved)):
            return False
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping={"status": JobStatus.PENDING, "updated_at": now()})
            pipe.lpush(QUEUE_KEY, QueueMessage(job_id=job.job_id, action="resume", approved=approved, note=note).model_dump_json())
            await pipe.execute()
        return True

    async def next_message(self, timeout: int = QUEUE_WAIT_SECONDS) -> QueueMessage | None:
        item = await self.redis.brpop([QUEUE_KEY], timeout=timeout)
        if item is None:
            return None
        return QueueMessage.model_validate_json(item[1])

    @staticmethod
    def _serialize(job: Job) -> dict[str, str]:
        data = job.model_dump(mode="json", exclude_none=True)
        return {
            name: json.dumps(value, ensure_ascii=False) if name in JSON_FIELDS else str(value)
            for name, value in data.items()
        }
