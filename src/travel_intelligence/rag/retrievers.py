import re
import unicodedata

from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pinecone import AsyncIndex
from pydantic import ConfigDict, Field

from travel_intelligence.rag.schemas import ChunkMetadata


def tokenize(text: str) -> list[str]:
    """Minúsculas, sin acentos ni puntuación. Mantiene códigos como RS-1042."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.findall(r"[\w-]+", text)


def to_document(meta: ChunkMetadata) -> Document:
    return Document(page_content=meta.text, metadata=meta.model_dump(exclude={"text"}))


class PositiveScoreBM25Retriever(BM25Retriever):
    """BM25 que descarta los chunks sin ninguna palabra en común con la consulta (score 0)."""

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        scores = self.vectorizer.get_scores(self.preprocess_func(query))
        ranked = sorted(
            ((doc, score) for doc, score in zip(self.docs, scores) if score > 0), key=lambda pair: pair[1], reverse=True
        )
        return [doc for doc, _ in ranked[:self.k]]

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        # In-memory scoring of a few dozen chunks: no I/O, so it runs inline instead of in a thread.
        return self._get_relevant_documents(query, run_manager=run_manager.get_sync())


def build_bm25_retriever(metas: list[ChunkMetadata], top_k: int) -> PositiveScoreBM25Retriever:
    return PositiveScoreBM25Retriever.from_documents([to_document(m) for m in metas], preprocess_func=tokenize, k=top_k)


class PineconeRetriever(BaseRetriever):
    """Búsqueda vectorial asíncrona en el namespace de una agencia."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: AsyncIndex
    embeddings: Embeddings
    namespace: str
    top_k: int = Field(default=5, gt=0)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        raise NotImplementedError("PineconeRetriever is async only: use ainvoke")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        vector = await self.embeddings.aembed_query(query)
        response = await self.index.query(
            vector=vector, top_k=self.top_k, namespace=self.namespace, include_metadata=True
        )
        documents = []
        for match in response.matches:
            doc = to_document(ChunkMetadata(**match.metadata))
            doc.metadata["score"] = match.score
            documents.append(doc)
        return documents
