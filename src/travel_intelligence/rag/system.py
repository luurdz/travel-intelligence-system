import asyncio
import time

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pinecone import AsyncIndex

from travel_intelligence.agencies.models import AgencyProfile
from travel_intelligence.rag.ingest import fetch_corpus
from travel_intelligence.rag.retrievers import PineconeRetriever, build_bm25_retriever
from travel_intelligence.rag.schemas import ChunkMetadata
from travel_intelligence.settings import Settings


class RAGSystem:
    """Búsqueda híbrida (BM25 + Pinecone, fusionadas con RRF) sobre los documentos de una agencia."""

    def __init__(
        self,
        index: AsyncIndex,
        embeddings: Embeddings,
        namespace: str,
        metas: list[ChunkMetadata],
        top_k: int = 5,
        weights: tuple[float, float] = (0.3, 0.7),
    ):
        self.top_k = top_k
        self.corpus_size = len(metas)
        retrievers = [PineconeRetriever(index=index, embeddings=embeddings, namespace=namespace, top_k=top_k)]
        if metas:
            retrievers.insert(0, build_bm25_retriever(metas, top_k))
        else:
            weights = (1.0,)
        self.ensemble = EnsembleRetriever(retrievers=retrievers, weights=list(weights[-len(retrievers):]))

    async def aretrieve(self, question: str) -> list[Document]:
        documents = await self.ensemble.ainvoke(question)
        return documents[:self.top_k]


class AgencyRAGRegistry:
    """Un RAGSystem por agencia. El corpus de BM25 se lee de Pinecone y se refresca cada RAG_CORPUS_TTL_SECONDS."""

    def __init__(self, index: AsyncIndex, embeddings: Embeddings, settings: Settings):
        self.index = index
        self.embeddings = embeddings
        self.settings = settings
        self._systems: dict[str, tuple[float, RAGSystem]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def get(self, agency: AgencyProfile) -> RAGSystem:
        cached = self._systems.get(agency.agency_id)
        if cached and time.monotonic() - cached[0] < self.settings.rag_corpus_ttl_seconds:
            return cached[1]
        lock = self._locks.setdefault(agency.agency_id, asyncio.Lock())
        async with lock:
            cached = self._systems.get(agency.agency_id)
            if cached and time.monotonic() - cached[0] < self.settings.rag_corpus_ttl_seconds:
                return cached[1]
            metas = await fetch_corpus(self.index, agency.namespace)
            system = RAGSystem(
                index=self.index,
                embeddings=self.embeddings,
                namespace=agency.namespace,
                metas=metas,
                top_k=self.settings.rag_top_k,
                weights=self.settings.rag_weights,
            )
            self._systems[agency.agency_id] = (time.monotonic(), system)
            return system
