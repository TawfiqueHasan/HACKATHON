"""Load the KB JSON and index it into ChromaDB.

Run standalone to (re)build the index:
    python knowledge_base.py --rebuild
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from config import config

logger = logging.getLogger(__name__)


def load_kb(path: str | None = None) -> List[Dict[str, Any]]:
    """Load the KB JSON file. Raises if the file is missing or malformed."""
    kb_path = Path(path or config.KB_JSON_PATH)
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base not found: {kb_path}")
    with kb_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("KB JSON must be a list of chunks")
    return data


def _get_client() -> chromadb.PersistentClient:
    """Return a persistent Chroma client rooted at the configured path."""
    Path(config.CHROMA_DB_PATH).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=config.CHROMA_DB_PATH,
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )


def get_collection(embedder: SentenceTransformer | None = None):
    """Return (or create) the KB collection. Embeddings are supplied manually
    so we can use a multilingual sentence-transformers model consistently.
    """
    client = _get_client()
    return client.get_or_create_collection(
        name=config.CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def index_kb(rebuild: bool = False) -> int:
    """Embed and upsert every KB chunk. Returns the number of docs indexed."""
    logger.info("Loading embedding model: %s", config.EMBEDDING_MODEL_NAME)
    embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

    if rebuild:
        chroma_path = Path(config.CHROMA_DB_PATH)
        if chroma_path.exists():
            logger.info("Removing existing Chroma store at %s", chroma_path)
            shutil.rmtree(chroma_path)

    collection = get_collection(embedder)
    docs = load_kb()

    ids = [d["id"] for d in docs]
    texts = [d["text"] for d in docs]
    # Chroma disallows None in metadata values -> coerce.
    metadatas = [_clean_metadata(d["metadata"]) for d in docs]

    logger.info("Embedding %d chunks...", len(texts))
    embeddings = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    logger.info("Indexed %d chunks into '%s'", len(texts), config.CHROMA_COLLECTION)
    return len(texts)


def _clean_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Chroma metadata values must be str/int/float/bool. Coerce None -> 'null'."""
    cleaned: Dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            cleaned[k] = "null"
        elif isinstance(v, (str, int, float, bool)):
            cleaned[k] = v
        else:
            cleaned[k] = str(v)
    return cleaned


def get_kb_stats() -> Dict[str, Any]:
    """Return count + sample IDs for diagnostics."""
    collection = get_collection()
    return {
        "collection": config.CHROMA_COLLECTION,
        "count": collection.count(),
        "path": config.CHROMA_DB_PATH,
    }


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description="Build / rebuild the KB index")
    parser.add_argument("--rebuild", action="store_true", help="Wipe and rebuild")
    args = parser.parse_args()
    n = index_kb(rebuild=args.rebuild)
    print(f"Indexed {n} chunks. Stats: {get_kb_stats()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
