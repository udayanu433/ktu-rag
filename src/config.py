import os
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

DOCUMENT_DIR = BASE_DIR / "data" / "documents"

COLLECTION_NAME = "ktu_documents"

QDRANT_URL = "http://localhost:6333"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# LLM_MODEL = "qwen2.5:1.5b"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

CHUNK_SIZE = 1200

CHUNK_OVERLAP = 200

TOP_K = 5