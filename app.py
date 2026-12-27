import os
import streamlit as st

from db import clear_documents, list_sources
from ingest import ingest_pdf
from rag import answer

st.set_page_config(page_title="College Notes AI", page_icon="🎓", layout="centered")
st.title("🎓 College Notes AI Chatbot")
st.caption("Ask questions about your college PDFs and get answers with sources.")

os.makedirs("data", exist_ok=True)


def clear_chat():
    st.session_state.messages = []


def delete_documents():
    try:
        clear_documents()
    except Exception as e:
        st.session_state.delete_error = str(e)


def show_sources(sources):
    with st.expander("Sources"):
        for s in sources:
            st.write(f"📘 {s['source']} — Page {s['page']} (score {s['score']})")


# ---------- Sidebar: PDF upload ----------
with st.sidebar:
    st.header("📄 Upload PDFs")
    files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Process PDFs") and files:
        for f in files:
            path = os.path.join("data", f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            with st.spinner(f"Processing {f.name}..."):
                n = ingest_pdf(path, f.name)
            if n:
                st.success(f"{f.name}: {n} chunks saved")
            else:
                st.warning(f"{f.name}: No text found. Is this a scanned PDF?")

    st.divider()
    st.subheader("Saved documents")
    try:
        docs = list_sources()
        if docs:
            for d in docs:
                st.write("•", d)
        else:
            st.info("No documents uploaded yet.")
    except Exception as e:
        st.error(f"Database error: {e}")

    if "delete_error" in st.session_state:
        st.error(f"Could not clear documents: {st.session_state.pop('delete_error')}")

    left, right = st.columns([2, 3])
    with left:
        st.button("Clear chat", on_click=clear_chat)
    with right:
        with st.popover("Clear documents"):
            st.write("This will delete all saved documents. Are you sure?")
            st.button("Yes, delete all", on_click=delete_documents)

# ---------- Chat ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])

question = st.chat_input("Type your question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your notes..."):
            try:
                ans, sources = answer(question)
            except Exception as e:
                ans, sources = f"Something went wrong: {e}", []
        st.markdown(ans)
        if sources:
            show_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": ans, "sources": sources})
