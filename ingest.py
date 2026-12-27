import os
import sys
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP
from db import get_collection, ensure_vector_index
from embedder import embed_documents


def extract_pages(pdf_path):
    doc = pymupdf.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    doc.close()
    return pages


def make_chunks(pdf_path, source_name=None):
    source_name = source_name or os.path.basename(pdf_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = []
    for p in extract_pages(pdf_path):
        for piece in splitter.split_text(p["text"]):
            chunks.append({"text": piece, "source": source_name, "page": p["page"]})
    return chunks


def ingest_pdf(pdf_path, source_name=None):
    """PDF -> chunks -> embeddings -> MongoDB. Returns the number of chunks."""
    source_name = source_name or os.path.basename(pdf_path)
    chunks = make_chunks(pdf_path, source_name)
    if not chunks:
        print(f"{source_name}: No text found (scanned PDF? OCR is required).")
        return 0

    vectors = embed_documents([c["text"] for c in chunks])
    for c, v in zip(chunks, vectors):
        c["embedding"] = v

    col = get_collection()
    col.delete_many({"source": source_name})  # prevent duplicates
    col.insert_many(chunks)
    ensure_vector_index(wait=False)
    print(f"{source_name}: {len(chunks)} chunks saved.")
    return len(chunks)


def ingest_folder(folder="data"):
    files = [f for f in os.listdir(folder) if f.lower().endswith(".pdf")]
    if not files:
        print(f"No PDF files found in the '{folder}' folder.")
        return
    for f in files:
        ingest_pdf(os.path.join(folder, f), f)
    ensure_vector_index(wait=True)


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "data"
    ingest_folder(folder)
