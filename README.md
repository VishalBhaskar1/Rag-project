# 📚 Document-Based RAG Question-Answering Assistant

A modular **Retrieval-Augmented Generation (RAG)** application built using **Python**, **LangChain**, and **ChromaDB**. This system enables users to upload custom documents, convert them into semantic vector embeddings, and ask natural-language questions to receive accurate, context-grounded answers directly from their documents—minimizing AI hallucinations.

---

## 🛠️ Tech Stack & Tools Used
- **Programming Language:** Python 3.9+
- **Orchestration Framework:** LangChain (`langchain`, `langchain-community`, `langchain-core`)
- **Vector Database:** ChromaDB (`chromadb`) for persistent local vector storage & similarity search
- **LLM & Embeddings Integration:** OpenAI / Google Gemini / HuggingFace *(configured via `src/config.py`)*
- **Document Loaders & Splitters:** PyPDF / TextLoader & RecursiveCharacterTextSplitter
- **Environment Management:** `python-dotenv` for secure API key handling
- **User Interface:** Streamlit / Python CLI *(configured in `app.py`)*

---

## 📋 Prerequisites (Program Run Karne Se Pehle Kya Hona Chahiye)

Is project ko apne system par run karne se pehle neeche di gayi cheezein aur Python libraries install honi zaroori hain:

### 1. System Requirements
- **Python:** Version **3.9 ya usse upar** (`python --version` se check karein)
- **pip:** Python Package Installer (`pip --version`)
- **Git:** Repository clone karne ke liye
- **API Key:** Jis LLM provider (OpenAI / Gemini / Groq) ka use `src/config.py` mein kiya gaya hai, uski valid API Key

### 2. Required Python Libraries (`requirements.txt`)
Program chalane se pehle ye core libraries installed honi chahiye (jo `requirements.txt` se ek hi command mein install ho jayengi):
- `langchain` & `langchain-community` — RAG pipeline aur document loaders ke liye
- `chromadb` — Document embeddings store aur search karne ke liye
- `pypdf` — PDF documents se text extract karne ke liye
- `python-dotenv` — `.env` file se secret API keys load karne ke liye
- `streamlit` *(ya aapka UI framework)* — Web interface run karne ke liye
- `openai` / `langchain-google-genai` / `sentence-transformers` — LLM aur Embeddings generate karne ke liye

---

## 🏗️ How It Works (RAG Architecture Flow)
1. **Document Ingestion (`src/ingestion.py`):** User ke uploaded documents (PDF/TXT) ko load karke chhote-chhote overlapping chunks mein split kiya jata hai.
2. **Embedding & Vector Storage (`src/vector_store.py`):** Har text chunk ko numerical vector (embedding) mein convert karke **ChromaDB** (`chroma_db/`) mein store kiya jata hai.
3. **Retrieval & Response Generation (`src/rag_chain.py`):** Jab user koi sawaal poochta hai, toh system ChromaDB se sabse relevant chunks retrieve karta hai aur unhe prompt ke saath LLM ko bhej kar accurate answer generate karta hai.
4. **User Interface (`app.py`):** Document upload karne aur real-time chat/Q&A karne ke liye clean interface provide karta hai.

---

## 📂 Project Structure
```text
Rag-project/
├── app.py                 # Main entry point: User Interface & RAG pipeline integration
├── requirements.txt       # List of all required Python dependencies
├── .gitignore             # Excludes venv/, .env, __pycache__/, and local chroma_db/
└── src/
    ├── __init__.py        # Marks src as a Python package
    ├── config.py          # Central configuration (API keys, model names, chunk sizes, paths)
    ├── ingestion.py       # Document loading and text chunking logic
    ├── vector_store.py    # ChromaDB setup, embedding creation, and retriever logic
    └── rag_chain.py       # Core RAG prompt template and LLM chain execution

## For clone repo
git clone [https://github.com/VishalBhaskar1/Rag-project.git](https://github.com/VishalBhaskar1/Rag-project.git)
cd Rag-project

## create virtual environment and atctivate ( for windows)
python -m venv venv
venv\Scripts\activate

## create virtual environment and atctivate ( for mac/linus)
python3 -m venv venv
source venv/bin/activate
## Install requrment library
pip install --upgrade pip
pip install -r requirements.txt

## creat .env file and add api key
OPENAI_API_KEY=your_actual_api_key_here

## command for run project
# Agar app.py Streamlit par bana hai:
streamlit run app.py

# Agar app.py standard Python script par bana hai:
python app.py

Team & Contributions
Vishal Bhaskar (@VishalBhaskar1) — System Architecture, Configuration Management (src/config.py), and Core RAG Chain Logic (src/rag_chain.py)

Dinesh (@dinesh2026ca033) — Document Ingestion & Chunking (src/ingestion.py) and ChromaDB Vector Store Integration (src/vector_store.py)

Ruchika Rajput (@ruchikaarajput) — Application User Interface (app.py) and Frontend-Backend Pipeline Integration


GitHub par paste karke **Commit changes** karne ke baad, apne VS Code terminal mein ek baar **`git pull origin main`** zaroor chala lein taaki aapke PC par bhi ye file update ho jaye!
 


