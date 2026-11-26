import pytest

from travel_intelligence.rag.ingest import chunk_id, clean_text, plan_changes
from travel_intelligence.rag.retrievers import build_bm25_retriever, tokenize
from travel_intelligence.rag.schemas import ChunkMetadata


def make_meta(source: str, chunk_index: int, content_hash: str) -> ChunkMetadata:
    return ChunkMetadata(source=source, category="pagos", section="1. Seña", chunk_index=chunk_index, content_hash=content_hash, text="texto")


# Loader and splitter, on the real documents of both agencies

def test_footer_and_front_matter_are_removed(rumbo_metas, andes_metas):
    for meta in rumbo_metas + andes_metas:
        assert "Documento interno" not in meta.text
        assert "category:" not in meta.text
        assert meta.section


def test_chunk_ids_are_unique_and_indexes_restart_per_file(rumbo_metas):
    assert len({chunk_id(m) for m in rumbo_metas}) == len(rumbo_metas)
    for source in {m.source for m in rumbo_metas}:
        indexes = [m.chunk_index for m in rumbo_metas if m.source == source]
        assert indexes == list(range(len(indexes)))


def test_clean_text_removes_any_agency_footer():
    text = "Hola\n\nAndes Travel · Mendoza · Documento interno · Versión 2026.1\n\n\n\nChau"
    assert clean_text(text) == "Hola\n\nChau"


# Incremental ingestion

def test_plan_changes_detects_new_modified_and_removed_chunks():
    local = [make_meta("a.md", 0, "same"), make_meta("a.md", 1, "new-hash"), make_meta("b.md", 0, "h")]
    existing = {"a.md-0": "same", "a.md-1": "old-hash", "c.md-0": "h"}

    to_upsert, to_delete = plan_changes(local, existing)

    assert [chunk_id(m) for m in to_upsert] == ["a.md-1", "b.md-0"]
    assert to_delete == ["c.md-0"]


# BM25

def test_tokenize_normalizes_and_keeps_codes():
    assert tokenize("¿Qué hago con el error RS-1042?") == ["que", "hago", "con", "el", "error", "rs-1042"]


async def test_bm25_async_finds_exact_error_code(rumbo_metas):
    docs = await build_bm25_retriever(rumbo_metas, top_k=5).ainvoke("error RS-1042")
    assert docs[0].metadata["source"] == "manual_sistema_de_reservas.md"


async def test_bm25_returns_nothing_for_unrelated_words(rumbo_metas):
    assert await build_bm25_retriever(rumbo_metas, top_k=5).ainvoke("pizza margarita") == []


async def test_bm25_of_each_agency_only_sees_its_own_catalog(rumbo_metas, andes_metas):
    andes_docs = await build_bm25_retriever(andes_metas, top_k=5).ainvoke("Machu Picchu")
    rumbo_docs = await build_bm25_retriever(rumbo_metas, top_k=5).ainvoke("Machu Picchu")
    assert andes_docs == []
    assert "Machu Picchu" in rumbo_docs[0].page_content


# Pinecone (real index created by scripts/bootstrap.py)

@pytest.mark.integration
async def test_hybrid_search_is_isolated_per_agency(settings, rumbo_sur, andes_travel):
    from travel_intelligence.llm import build_embeddings
    from travel_intelligence.rag.index import connect_pinecone, open_index
    from travel_intelligence.rag.system import AgencyRAGRegistry

    pc = connect_pinecone(settings)
    index = await open_index(pc, settings)
    try:
        registry = AgencyRAGRegistry(index, build_embeddings(settings), settings)
        rumbo = await (await registry.get(rumbo_sur)).aretrieve("seña para confirmar la reserva")
        andes = await (await registry.get(andes_travel)).aretrieve("seña para confirmar la reserva")
    finally:
        await index.close()
        await pc.close()

    assert any("30%" in doc.page_content for doc in rumbo)
    assert any("40%" in doc.page_content for doc in andes)
    assert not any("Rumbo Sur" in doc.page_content for doc in andes)
