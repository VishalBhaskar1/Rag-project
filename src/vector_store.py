import os
import re
import shutil
import streamlit as st
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from src.config import EMBEDDING_MODEL, TOP_K_RESULTS

PERSIST_DIR = "./chroma_db"
@st.cache_resource(show_spinner=False)
def _get_embeddings():
    """Embedding model ko RAM mein cache rakhta hai taaki har rerun par load na ho."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"local_files_only": True}
    )

def _get_embeddings():
    """Local CPU par chalne wala fast & free embedding model (No rate limits)."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def create_vector_store(chunks, api_key=None):
    """Chunks ko locally embed karke disk par permanently save karta hai."""
    if not chunks:
        st.error("❌ Koi readable text nahi mila.")
        st.stop()

    embeddings = _get_embeddings()
    batch_size = 500
    vectorstore = None
    progress_bar = st.progress(0, text="Locally embeddings generate ho rahe hain...")

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=PERSIST_DIR
            )
        else:
            vectorstore.add_documents(batch)

        progress = min((i + batch_size) / len(chunks), 1.0)
        progress_bar.progress(progress, text=f"Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")

    progress_bar.empty()
    return vectorstore

def add_to_vector_store(chunks, api_key=None):
    """Purane saved ChromaDB ko delete kiye bina naye chunks usi mein append karta hai."""
    if not chunks:
        st.error("❌ Koi readable text nahi mila (Check karein ki PDF scanned image toh nahi hai).")
        st.stop()

    # Naye manual chunks ko tag karein taaki retrieval mein inhe priority mile
    for doc in chunks:
        doc.metadata["is_manual_upload"] = True

    embeddings = _get_embeddings()
    vectorstore = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings
    )

    batch_size = 500
    progress_bar = st.progress(0, text="Naye chunks existing Knowledge Base mein add ho rahe hain...")

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        vectorstore.add_documents(batch)
        progress = min((i + batch_size) / len(chunks), 1.0)
        progress_bar.progress(progress, text=f"Added {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")

    progress_bar.empty()
    return vectorstore

@st.cache_resource(show_spinner=False)
def load_existing_vector_store(api_key=None):
    """Pehle se saved local database ko load karta hai."""
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        return Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=_get_embeddings()
        )
    return None

def clear_vector_store():
    """Purane saved database ko delete karta hai."""
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR, ignore_errors=True)

def retrieve_relevant_docs(vectorstore, query):
    """Hybrid Retrieval: Semantic search + Exact Entity ID match across all stored chunks."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_RESULTS})
    initial_docs = retriever.invoke(query)
    # Manual uploaded files ke top chunks bhi zaroor include karein
    try:
        manual_docs = vectorstore.similarity_search(query, k=8, filter={"is_manual_upload": True})
        initial_docs.extend(manual_docs)
    except Exception:
        pass

    # Query + pehle pass ke chunks se saari Entity IDs (CR-208, PAY-8801, EMP-040, etc.) nikalna
    combined_text = query + " " + " ".join(doc.page_content for doc in initial_docs)
    entity_ids = set(re.findall(r"\b(?:CR|PAY|EMP|EM|SL)-\d+\b", combined_text, flags=re.IGNORECASE))
    entity_ids = {eid.upper() for eid in entity_ids}

    all_docs = list(initial_docs)
    seen_contents = {doc.page_content for doc in all_docs}

    # Exact Keyword / ID Lookup directly from ChromaDB (SQLite, Emails, Slack, PDFs sabke liye)
    if entity_ids:
        stored = vectorstore.get(include=["documents", "metadatas"])
        for text, meta in zip(stored.get("documents", []), stored.get("metadatas", [])):
            if not text or text in seen_contents:
                continue
            if any(eid in text for eid in entity_ids):
                all_docs.append(Document(page_content=text, metadata=meta or {}))
                seen_contents.add(text)

    return all_docs[:35]