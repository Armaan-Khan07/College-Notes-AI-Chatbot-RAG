import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MONGODB_URI = os.getenv("MONGODB_URI")

# Model names can be overridden in .env (check the AI Studio docs for the latest names)
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
# Used automatically when the main model is busy
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-3.5-flash-lite")

# MongoDB
DB_NAME = "college_rag"
COLLECTION_NAME = "chunks"
INDEX_NAME = "vector_index"

# Embedding dimension: must be the SAME in the Atlas index and the embeddings
EMBED_DIM = 768

# Chunking
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Retrieval
TOP_K = 8
MIN_SCORE = 0.5  # chunks scoring below this are ignored (tune if needed)

if not GEMINI_API_KEY or not MONGODB_URI:
    raise RuntimeError("Set GEMINI_API_KEY and MONGODB_URI in the .env file.")
