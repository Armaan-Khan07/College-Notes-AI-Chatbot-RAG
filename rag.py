import time

from google.genai import errors, types

from config import FALLBACK_MODEL, LLM_MODEL, INDEX_NAME, TOP_K, MIN_SCORE
from db import get_collection
from embedder import client, embed_query

SYSTEM_PROMPT = """You are a College Notes assistant.
Rules:
1. Answer only from the CONTEXT (chunks of notes) given below. Do not add facts of your own.
2. If the context contains any information relevant to the question, use it to give a complete, clear answer. Read all chunks together first, because the answer may be spread across several of them.
3. Only when the context is completely unrelated to the question, reply: "I could not find this information in your notes."
4. Always answer in clear, professional English, unless the user explicitly asks for another language.
5. If the question says "explain", "describe" or "give an account", answer in detail using points.
"""


def retrieve(question, top_k=TOP_K):
    qvec = embed_query(question)
    pipeline = [
        {
            "$vectorSearch": {
                "index": INDEX_NAME,
                "path": "embedding",
                "queryVector": qvec,
                "numCandidates": 100,
                "limit": top_k,
            }
        },
        {
            "$project": {
                "_id": 0,
                "text": 1,
                "source": 1,
                "page": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    results = list(get_collection().aggregate(pipeline))
    return [r for r in results if r["score"] >= MIN_SCORE]


def build_context(chunks):
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"[{i}] (Source: {c['source']}, Page {c['page']})\n{c['text']}")
    return "\n\n".join(parts)


def answer(question):
    """Returns (answer_text, sources_list)."""
    start = time.time()
    chunks = retrieve(question)
    print(f"[RAG] Search took {time.time() - start:.1f}s", flush=True)
    print(f"[RAG] chunks found: {len(chunks)}", [(c["page"], round(c["score"], 3)) for c in chunks], flush=True)
    if not chunks:
        return "No relevant content was found. Please check the search index or MIN_SCORE.", []

    prompt = f"CONTEXT:\n{build_context(chunks)}\n\nQUESTION: {question}"
    res = None
    start = time.time()
    models = list(dict.fromkeys([LLM_MODEL, FALLBACK_MODEL, "gemini-3.1-flash-lite"]))
    for model in models * 2:  # try every model, then one more round
        try:
            res = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.2,
                ),
            )
            break
        except errors.ServerError:
            print(f"[RAG] {model} is busy.", flush=True)
            time.sleep(2)

    print(f"[RAG] Gemini took {time.time() - start:.1f}s", flush=True)

    if res is None:
        return "The AI model is busy right now. Please try again in a few minutes.", []

    text = (res.text or "").strip()
    print(f"[RAG] Gemini reply: {len(text)} characters", flush=True)
    if not text:
        return "The model returned an empty response. Please try again.", []

    seen, sources = set(), []
    for c in chunks:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"source": c["source"], "page": c["page"], "score": round(c["score"], 3)})
    return text, sources


if __name__ == "__main__":
    q = input("Question: ")
    a, s = answer(q)
    print("\nAnswer:", a)
    print("Sources:", s)
