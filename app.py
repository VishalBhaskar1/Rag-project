import os
import streamlit as st
from src.config import GOOGLE_API_KEY
from src.ingestion import (
    load_and_split_files,
    load_from_local_folder,
    load_from_github_url,
)
from src.vector_store import (
    PERSIST_DIR,
    create_vector_store,
    add_to_vector_store,
    load_existing_vector_store,
    clear_vector_store,
    retrieve_relevant_docs,
)
from src.rag_chain import generate_answer

st.set_page_config(page_title="Enterprise RAG Assistant", page_icon="⚡", layout="wide")

st.title("⚡ Modular Gemini RAG Assistant")
st.caption("Powered by Gemini 3.5 Flash Lite & Persistent ChromaDB | Offline Saved KB, Local Folder, GitHub Repo & Multi-File Support")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = load_existing_vector_store()
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("📁 Configuration")
    api_key = st.text_input("Gemini API Key:", value=GOOGLE_API_KEY, type="password")

    st.divider()
    source_mode = st.radio(
        "Naya Dataset Load Karein:",
        ["Local Folder Path (Offline)", "GitHub Repo Link", "Manual File Upload"],
        index=1
    )

    folder_path = ""
    github_url = ""
    uploaded_files = None

    if source_mode == "Local Folder Path (Offline)":
        folder_path = st.text_input("Local Folder Path:", placeholder=r"C:\path\to\mwi_dataset")
    elif source_mode == "GitHub Repo Link":
        github_url = st.text_input("GitHub Repo URL:", value="https://github.com/Application-Club-MN")
    else:
        uploaded_files = st.file_uploader(
            "Files Upload Karein (PDF, DOCX, TXT, CSV, JSON, MD, DB):",
            accept_multiple_files=True
        )

    col1, col2 = st.columns(2)
    build_fresh = col1.button("🔄 Fresh Build", use_container_width=True)
    append_kb = col2.button("➕ Add to KB", use_container_width=True)

    if build_fresh or append_kb:
        chunks = []
        try:
            with st.spinner("Files read aur chunk ho rahi hain..."):
                if source_mode == "Local Folder Path (Offline)" and folder_path.strip():
                    chunks = load_from_local_folder(folder_path.strip())
                elif source_mode == "GitHub Repo Link" and github_url.strip():
                    chunks = load_from_github_url(github_url.strip())
                elif source_mode == "Manual File Upload" and uploaded_files:
                    chunks = load_and_split_files(uploaded_files)
                else:
                    st.warning("⚠️ Pehle valid folder path, GitHub link, ya files select karein.")
        except Exception as e:
            st.error(f"❌ Error: {e}")

        if chunks:
            if build_fresh:
                clear_vector_store()
                st.session_state.vectorstore = create_vector_store(chunks)
                st.success(f"✅ Fresh KB ready! ({len(chunks)} chunks)")
            elif append_kb:
                st.session_state.vectorstore = add_to_vector_store(chunks)
                st.success(f"✅ {len(chunks)} naye chunks existing KB mein jud gaye!")

    if st.session_state.vectorstore is not None:
        st.info("🟢 Knowledge Base Loaded & Ready")
    else:
        st.warning("🟡 Koi Knowledge Base load nahi hai")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if query := st.chat_input("Dataset se apna sawaal poochein..."):
    if not api_key:
        st.error("❌ Sidebar mein apni Gemini API Key daalein.")
        st.stop()
    if st.session_state.vectorstore is None:
        st.error("❌ Pehle sidebar se Knowledge Base build ya load karein.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Multi-hop evidence search aur answer generate ho raha hai..."):
            relevant_docs = retrieve_relevant_docs(st.session_state.vectorstore, query)
            answer, sources = generate_answer(query, relevant_docs, api_key)
            st.markdown(answer)
            if sources:
                with st.expander("📚 Retrieved Sources"):
                    for src in sources:
                        st.write(f"- {src}")

    st.session_state.messages.append({"role": "assistant", "content": answer})