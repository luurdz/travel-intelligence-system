import uuid
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr


def call(name: str, **args: Any) -> AIMessage:
    """Respuesta del modelo que llama a una tool (o devuelve una salida estructurada con ese esquema)."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}"}])


class ScriptedChatModel(BaseChatModel):
    """Modelo falso que devuelve las respuestas en el orden dado. Sirve para probar el grafo sin llamar a un LLM."""

    responses: list[AIMessage]
    _position: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if self._position >= len(self.responses):
            raise AssertionError(f"Unexpected model call number {self._position + 1}")
        message = self.responses[self._position]
        self._position += 1
        return ChatResult(generations=[ChatGeneration(message=message)])

    @property
    def calls(self) -> int:
        return self._position


class FakeRAG:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self.queries: list[str] = []

    async def aretrieve(self, question: str) -> list[Document]:
        self.queries.append(question)
        return self.documents
