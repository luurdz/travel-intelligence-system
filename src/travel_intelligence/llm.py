from langchain_anthropic import ChatAnthropic
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from travel_intelligence.settings import Settings

CHAT_MODELS: dict[str, type[BaseChatModel]] = {
    "gemini": ChatGoogleGenerativeAI,
    "openai": ChatOpenAI,
    "anthropic": ChatAnthropic,
}

EMBEDDING_MODELS: dict[str, type[Embeddings]] = {
    "gemini": GoogleGenerativeAIEmbeddings,
    "openai": OpenAIEmbeddings,
}


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Modelo de chat compartido por todos los agentes, con un único rate limiter para todos los jobs."""
    rate_limiter = InMemoryRateLimiter(requests_per_second=settings.llm_requests_per_minute / 60, max_bucket_size=1)
    return CHAT_MODELS[settings.llm_provider](
        model=settings.llm_model,
        api_key=settings.api_key_for(settings.llm_provider),
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.llm_timeout_seconds,
        rate_limiter=rate_limiter,
    )


def build_embeddings(settings: Settings) -> Embeddings:
    return EMBEDDING_MODELS[settings.embedding_provider](
        model=settings.embedding_model,
        api_key=settings.api_key_for(settings.embedding_provider),
    )
