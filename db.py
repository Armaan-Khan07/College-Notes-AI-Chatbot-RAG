import time
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

from config import MONGODB_URI, DB_NAME, COLLECTION_NAME, INDEX_NAME, EMBED_DIM

_client = MongoClient(MONGODB_URI)


def get_collection():
    return _client[DB_NAME][COLLECTION_NAME]


def ensure_vector_index(wait=True):
    """Create the Atlas Vector Search index if it does not already exist."""
    col = get_collection()
    existing = [i["name"] for i in col.list_search_indexes()]
    if INDEX_NAME in existing:
        return

    model = SearchIndexModel(
        name=INDEX_NAME,
        type="vectorSearch",
        definition={
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": EMBED_DIM,
                    "similarity": "cosine",
                }
            ]
        },
    )
    col.create_search_index(model=model)
    print("Creating the vector index...")

    if wait:
        for _ in range(60):
            idx = list(col.list_search_indexes(INDEX_NAME))
            if idx and idx[0].get("queryable"):
                print("Index ready.")
                return
            time.sleep(5)
        print("The index is still building. Please try again shortly.")


def list_sources():
    return sorted(get_collection().distinct("source"))


def clear_documents():
    """Delete all saved chunks. The vector index is kept."""
    get_collection().delete_many({})
