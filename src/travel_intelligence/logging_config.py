import logging

from travel_intelligence.settings import Settings

NOISY_LOGGERS = ("httpx", "httpcore", "google_genai", "pinecone", "urllib3")


def configure_logging(settings: Settings) -> None:
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
