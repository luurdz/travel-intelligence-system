import hashlib
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pinecone import AsyncIndex

from travel_intelligence.rag.schemas import ChunkMetadata

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
BATCH_SIZE = 20  # 20 vectors of 3072 dimensions stay under the 2 MB limit of a Pinecone upsert
FOOTER_PATTERN = re.compile(r"^.*· Documento interno ·.*$", re.MULTILINE)


def clean_text(text: str) -> str:
    text = FOOTER_PATTERN.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_documents(docs_dir: Path) -> list[Document]:
    """Lee los .md de una agencia. La categoría sale del front matter y no queda en el texto."""
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            raise ValueError(f"{path.name} has no front matter")
        _, front_matter, body = text.split("---", 2)
        category = front_matter.strip().split(":", 1)[1].strip()
        documents.append(Document(page_content=clean_text(body), metadata={"source": path.name, "category": category}))
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Primero corta por sección '##' (que queda en la metadata) y después por tamaño en tokens."""
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("##", "section")], strip_headers=False)
    sections = []
    for document in documents:
        for section in header_splitter.split_text(document.page_content):
            sections.append(Document(page_content=section.page_content, metadata={**document.metadata, **section.metadata}))
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(sections)


def build_chunk_metadata(chunks: list[Document]) -> list[ChunkMetadata]:
    results = []
    counters: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        chunk_index = counters.get(source, 0)
        counters[source] = chunk_index + 1
        results.append(
            ChunkMetadata(
                source=source,
                category=chunk.metadata["category"],
                section=chunk.metadata.get("section", "General"),
                chunk_index=chunk_index,
                content_hash=hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest(),
                text=chunk.page_content,
            )
        )
    return results


def load_chunk_metas(docs_dir: Path) -> list[ChunkMetadata]:
    return build_chunk_metadata(split_documents(load_documents(docs_dir)))


def chunk_id(meta: ChunkMetadata) -> str:
    return f"{meta.source}-{meta.chunk_index}"


async def fetch_corpus(index: AsyncIndex, namespace: str) -> list[ChunkMetadata]:
    """Trae todos los chunks de un namespace. Con esto se arma el BM25 sin leer archivos locales."""
    metas = []
    async for page in index.list(namespace=namespace):
        ids = [item.id for item in page]
        if not ids:
            continue
        response = await index.fetch(ids=ids, namespace=namespace)
        for vector in response.vectors.values():
            metas.append(ChunkMetadata(**vector.metadata))
    return sorted(metas, key=lambda meta: (meta.source, meta.chunk_index))


def plan_changes(metas: list[ChunkMetadata], existing: dict[str, str]) -> tuple[list[ChunkMetadata], list[str]]:
    """Compara los hashes locales con los de Pinecone: qué chunks subir y qué ids borrar."""
    to_upsert = [meta for meta in metas if existing.get(chunk_id(meta)) != meta.content_hash]
    local_ids = {chunk_id(meta) for meta in metas}
    to_delete = [cid for cid in existing if cid not in local_ids]
    return to_upsert, to_delete


async def upsert_chunks(index: AsyncIndex, embeddings: Embeddings, metas: list[ChunkMetadata], namespace: str) -> int:
    for start in range(0, len(metas), BATCH_SIZE):
        batch = metas[start:start + BATCH_SIZE]
        vectors = await embeddings.aembed_documents([meta.text for meta in batch])
        records = [
            {"id": chunk_id(meta), "values": vector, "metadata": meta.model_dump()} for meta, vector in zip(batch, vectors)
        ]
        await index.upsert(vectors=records, namespace=namespace, show_progress=False)
    return len(metas)


async def sync_namespace(
    index: AsyncIndex, embeddings: Embeddings, docs_dir: Path, namespace: str
) -> tuple[int, int, int]:
    """Ingesta incremental de una agencia. Devuelve (subidos, borrados, sin cambios)."""
    metas = load_chunk_metas(docs_dir)
    existing = {chunk_id(meta): meta.content_hash for meta in await fetch_corpus(index, namespace)}
    to_upsert, to_delete = plan_changes(metas, existing)
    await upsert_chunks(index, embeddings, to_upsert, namespace)
    if to_delete:
        await index.delete(ids=to_delete, namespace=namespace)
    return len(to_upsert), len(to_delete), len(metas) - len(to_upsert)
