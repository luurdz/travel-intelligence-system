from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["cancelaciones", "equipaje", "seguros", "paquetes", "sistemas", "fidelidad", "pagos", "emergencias"]


class ChunkMetadata(BaseModel):
    """Metadata que se guarda en Pinecone con el vector de cada chunk."""

    source: str = Field(description="Archivo del que sale el chunk, por ejemplo 'seguro_de_viaje.md'")
    category: Category = Field(description="Categoría del documento, tomada de su front matter")
    section: str = Field(description="Título de la sección '##' a la que pertenece el chunk")
    chunk_index: int = Field(ge=0, description="Posición del chunk dentro de su documento, desde 0")
    content_hash: str = Field(description="Hash del texto, para detectar cambios en la ingesta incremental")
    text: str = Field(description="Texto original del chunk, que se devuelve con los resultados")
