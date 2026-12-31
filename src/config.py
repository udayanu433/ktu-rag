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

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

CHUNK_SIZE = 1200

CHUNK_OVERLAP = 200

TOP_K = 10

# Pause between extraction calls, to stay inside the API rate limit
GRAPH_DELAY_SECONDS = float(os.getenv("GRAPH_DELAY_SECONDS", "4"))
