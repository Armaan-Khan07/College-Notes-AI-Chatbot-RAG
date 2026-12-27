from db import get_collection
from rag import retrieve, answer

Q = "Give an account on message ordering paradigms in distributed computing."

print("=== Check 1: 'message ordering' chunks in the database ===")
col = get_collection()
hits = list(col.find({"text": {"$regex": "message ordering", "$options": "i"}}, {"page": 1, "text": 1}))
print("Chunks found:", len(hits))
for h in hits:
    print("  page", h["page"], "|", h["text"][:100].replace("\n", " "))
print()

print("=== Check 2: Chunks returned by search (top 8) ===")
res = retrieve(Q, top_k=8)
print("Chunks found:", len(res))
for r in res:
    print("  page", r["page"], "score", round(r["score"], 3), "|", r["text"][:80].replace("\n", " "))
print()

print("=== Check 3: Final answer ===")
a, s = answer(Q)
print(a)
print(s)
