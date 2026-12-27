print("Step 1: Embedding check...")
from embedder import embed_query
v = embed_query("test")
print("OK, dimension =", len(v), "(expected 768)\n")

print("Step 2: MongoDB search check...")
from rag import retrieve
r = retrieve("major issues and challenges in distributed systems")
print("Chunks found:", len(r))
for x in r:
    print("  page", x["page"], "score", round(x["score"], 3))
print()

print("Step 3: Gemini answer check...")
from rag import answer
a, s = answer("Describe the major issues and challenges in distributed systems.")
print("Answer:", a)
print("Sources:", s)
