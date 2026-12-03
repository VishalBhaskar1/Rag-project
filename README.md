# 📚 Document-Based RAG Question-Answering Assistant

A Retrieval-Augmented Generation (RAG) system built with **Python**, **LangChain**, and **ChromaDB**. This application allows users to upload documents, index their content into vector embeddings, and ask natural-language questions to receive accurate, context-grounded answers.

---

## ✨ Key Features
- **Document Ingestion & Chunking:** Extracts text from source documents and splits it into optimized semantic chunks for high-precision retrieval.
- **Vector Storage with ChromaDB:** Converts document chunks into embeddings and persists them locally using ChromaDB for fast similarity search.
- **Context-Aware RAG Pipeline:** Retrieves the most relevant document passages and passes them to the LLM to minimize hallucinations.
- **Modular Architecture:** Cleanly separated ingestion, vector store, configuration, RAG chain, and UI layers.

---

## 📂 Project Structure
```text
Rag-project/
├── app.py                 # Main application UI and RAG pipeline integration
├── requirements.txt       # Python dependencies
├── .gitignore             # Excludes virtual environments, secrets, and local DB
└── src/
    ├── __init__.py        # Package initializer
    ├── config.py          # Environment variables, model settings, and paths
    ├── ingestion.py       # Document loading and text splitting logic
    ├── vector_store.py    # ChromaDB initialization and embedding storage
    └── rag_chain.py       # Core retrieval and LLM response generation chain
