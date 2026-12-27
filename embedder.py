import math
import time
from google import genai
from google.genai import types

from config import GEMINI_API_KEY, EMBED_MODEL, EMBED_DIM

client = genai.Client(api_key=GEMINI_API_KEY)

BATCH_SIZE = 50


def _normalize(vec):
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _embed_batch(texts, task_type, retries=5):
    for attempt in range(retries):
        try:
            res = client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBED_DIM,
                ),
            )
            return [_normalize(e.values) for e in res.embeddings]
        except Exception as e:
            wait = 2 ** attempt * 2
            print(f"Embedding error ({e}). Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("Embedding failed. Please check your API key and quota.")


def embed_documents(texts):
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        vectors.extend(_embed_batch(batch, "RETRIEVAL_DOCUMENT"))
        time.sleep(1)  # avoid hitting the free-tier rate limit
    return vectors


def embed_query(text):
    return _embed_batch([text], "RETRIEVAL_QUERY")[0]
