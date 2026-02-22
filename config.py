"""
Centralised configuration — loaded once at import time.
All values can be overridden via environment variables or a .env file.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / os.getenv("LIGHTRAG_WORKING_DIR", "lightrag_cache")

DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

# ── LLM: Novita AI / DeepSeek ─────────────────────────────────────────────────
NOVITA_API_KEY: str = os.getenv("NOVITA_API_KEY", "")
NOVITA_BASE_URL: str = os.getenv("NOVITA_BASE_URL", "https://api.novita.ai/openai")
DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek/deepseek-v3.2")

# ── Embeddings: local sentence-transformers ───────────────────────────────────
# BAAI/bge-small-en-v1.5: 384-dim, 512-token limit, ~90 MB download
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "384"))
EMBEDDING_MAX_TOKENS: int = 512  # bge-small context window

# ── LightRAG ──────────────────────────────────────────────────────────────────
LIGHTRAG_WORKING_DIR: str = str(CACHE_DIR)
CHUNK_TOKEN_SIZE: int = int(os.getenv("CHUNK_TOKEN_SIZE", "1200"))
CHUNK_OVERLAP_TOKEN_SIZE: int = int(os.getenv("CHUNK_OVERLAP_TOKEN_SIZE", "100"))

# ── Domain: Education Policy ──────────────────────────────────────────────────
EDUCATION_ENTITY_TYPES: list[str] = [
    "COUNTRY",
    "ORGANIZATION",
    "POLICY",
    "INITIATIVE",
    "PROGRAM",
    "FUNDING_TARGET",
    "GOAL",
    "OUTCOME",
    "INDICATOR",
    "REFORM",
    "ACTOR",
]
