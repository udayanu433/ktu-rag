from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DOCUMENT_DIR = BASE_DIR / "data" / "documents"

COLLECTION_NAME = "ktu_documents"

QDRANT_URL = "http://localhost:6333"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

LLM_MODEL = "qwen2.5:1.5b"

CHUNK_SIZE = 1200

CHUNK_OVERLAP = 200

TOP_K = 5