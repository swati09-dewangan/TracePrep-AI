"""Environment variables and project settings."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
CHROMA_DB_PATH = ROOT / os.getenv("CHROMA_DB_PATH", "chroma_db")
CHUNK_SIZE, CHUNK_OVERLAP = 1000, 200
DEFAULT_TOP_K = 5
MAX_CONTEXT_CHUNKS = 30
MAX_CLAIMS = 10


class ConfigError(Exception):
    """Raised when required configuration is missing."""


def get_api_key() -> str:
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key or key == "your_actual_api_key":
        raise ConfigError("GOOGLE_API_KEY is missing. Add it to the .env file in the project root and restart.")
    return key