"""Prepara el sistema: crea el índice de Pinecone, registra cada agencia de data/agencies,
sube sus documentos (ingesta incremental) y emite su API key si todavía no tiene una.

Uso: python scripts/bootstrap.py [--rotate-keys]
Las API keys nuevas se guardan en .agency_keys.json (no se sube al repo): en Redis solo queda el hash.
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from travel_intelligence.agencies.models import list_agency_dirs, load_agency_profile
from travel_intelligence.agencies.registry import agency_key, issue_api_key, save_agency
from travel_intelligence.llm import build_embeddings
from travel_intelligence.logging_config import configure_logging
from travel_intelligence.rag.index import connect_pinecone, ensure_index, open_index
from travel_intelligence.rag.ingest import sync_namespace
from travel_intelligence.redis_client import connect_redis
from travel_intelligence.settings import get_settings

KEYS_FILE = Path(".agency_keys.json")

logger = logging.getLogger("bootstrap")


def read_keys() -> dict[str, str]:
    return json.loads(KEYS_FILE.read_text(encoding="utf-8")) if KEYS_FILE.exists() else {}


async def main(rotate_keys: bool) -> None:
    settings = get_settings()
    configure_logging(settings)
    embeddings = build_embeddings(settings)
    dimension = len(await embeddings.aembed_query("dimension"))

    keys = read_keys()
    redis = connect_redis(settings)
    pc = connect_pinecone(settings)
    try:
        await ensure_index(pc, settings, dimension)
        index = await open_index(pc, settings)
        for agency_dir in list_agency_dirs(settings.data_dir):
            profile = load_agency_profile(agency_dir)
            await save_agency(redis, profile)
            upserted, deleted, unchanged = await sync_namespace(index, embeddings, agency_dir, profile.namespace)
            logger.info(
                "%s: upserted=%d deleted=%d unchanged=%d", profile.agency_id, upserted, deleted, unchanged
            )
            has_key = await redis.hexists(agency_key(profile.agency_id), "api_key_hash")
            if rotate_keys or not has_key or profile.agency_id not in keys:
                keys[profile.agency_id] = await issue_api_key(redis, profile.agency_id)
                logger.info("%s: new API key saved in %s", profile.agency_id, KEYS_FILE)
        await index.close()
    finally:
        await pc.close()
        await redis.aclose()
    KEYS_FILE.write_text(json.dumps(keys, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotate-keys", action="store_true", help="emite API keys nuevas para todas las agencias")
    asyncio.run(main(parser.parse_args().rotate_keys))
