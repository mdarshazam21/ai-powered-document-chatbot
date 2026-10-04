from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

CHROMA_DIR = BASE_DIR / "chroma_db"

CHAT_MODEL = "gemini-3.8-flash"

EMBEDDING_MODEL = "gemini-embedding-2-preview"

EMBEDDING_DIMENSIONS = 768

CHUNK_SIZE = 1000

CHUNK_OVERLAP = 150

RETRIEVAL_K = 4
