"""Application configuration loaded from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


class Config:
    """Central config object. Everything comes from env vars with safe defaults."""

    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    FLASK_SECRET_KEY: str = os.getenv("FLASK_SECRET_KEY", "dev-only-not-secure")

    CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", str(DATA_DIR / "chroma"))
    DATABASE_PATH: str = os.getenv("DATABASE_PATH", str(DATA_DIR / "sessions.db"))
    KB_JSON_PATH: str = os.getenv("KB_JSON_PATH", str(DATA_DIR / "bd_study_abroad_kb.json"))

    EMBEDDING_MODEL_NAME: str = os.getenv(
        "EMBEDDING_MODEL_NAME",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    # LLM provider: "ollama" (local) or "google" (Gemma via AI Studio)
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama").lower()
    GEMMA_MODEL_NAME: str = os.getenv("GEMMA_MODEL_NAME", "gemma-3-27b-it")
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "gemma4:e4b")

    CHROMA_COLLECTION: str = "bd_study_abroad"
    TOP_K: int = 5
    MAX_INPUT_CHARS: int = 2000
    RATE_LIMIT_PER_MIN: int = 20

    PORT: int = int(os.getenv("PORT", "5000"))
    DEBUG: bool = os.getenv("FLASK_ENV", "production").lower() == "development"


config = Config()
