"""Central configuration, loaded from environment variables (.env supported)."""
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")
    max_sub_questions: int = int(os.getenv("MAX_SUB_QUESTIONS", "4"))
    max_sources_per_question: int = int(os.getenv("MAX_SOURCES_PER_QUESTION", "4"))
    max_revisions: int = int(os.getenv("MAX_REVISIONS", "2"))


settings = Settings()
