from pinecone import AsyncIndex, AsyncPinecone, ServerlessSpec

from travel_intelligence.settings import Settings

METRIC = "cosine"


async def ensure_index(pc: AsyncPinecone, settings: Settings, dimension: int) -> None:
    """Crea el índice serverless si no existe. Si existe, verifica que la dimensión y la métrica coincidan."""
    name = settings.pinecone_index_name
    if await pc.has_index(name):
        info = await pc.describe_index(name)
        if info.dimension != dimension:
            raise ValueError(f"Index '{name}' has dimension {info.dimension}, the embedding model gives {dimension}")
        if info.metric != METRIC:
            raise ValueError(f"Index '{name}' uses metric {info.metric}, expected {METRIC}")
        return
    await pc.create_index(
        name=name,
        dimension=dimension,
        metric=METRIC,
        spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
    )


def connect_pinecone(settings: Settings) -> AsyncPinecone:
    return AsyncPinecone(api_key=settings.pinecone_api_key.get_secret_value())


async def open_index(pc: AsyncPinecone, settings: Settings) -> AsyncIndex:
    return await pc.index(settings.pinecone_index_name)
