import io
import os
import sqlite3
import tempfile
import zipfile
import requests
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP

SUPPORTED_EXTS = {".pdf", ".docx", ".md", ".txt", ".csv", ".json", ".log", ".db", ".sqlite", ".sqlite3"}

def _load_sqlite_db(db_path, original_name):
    """SQLite (.db) ke har table aur row ko readable documents mein convert karta hai."""
    docs = []
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")]

    for table in tables:
        cursor.execute(f"PRAGMA table_info({table});")
        columns = [col[1] for col in cursor.fetchall()]
        
        cursor.execute(f"SELECT * FROM {table};")
        rows = cursor.fetchall()
        
        for idx, row in enumerate(rows, start=1):
            row_text = ", ".join(f"{col}: {val}" for col, val in zip(columns, row))
            content = f"Database: {original_name} | Table: {table} | Row {idx} -> {row_text}"
            docs.append(Document(
                page_content=content,
                metadata={"source_file": f"{original_name} (Table: {table})"}
            ))
            
    conn.close()
    return docs

def _parse_single_file(file_path, display_name):
    """Ek single local file ko uske extension ke hisaab se Document list mein badalta hai."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTS:
        return []

    try:
        if ext == ".pdf":
            docs = PyPDFLoader(file_path).load()
        elif ext == ".docx":
            docs = Docx2txtLoader(file_path).load()
        elif ext == ".csv":
            docs = CSVLoader(file_path, encoding="utf-8").load()
        elif ext in {".db", ".sqlite", ".sqlite3"}:
            docs = _load_sqlite_db(file_path, display_name)
        else:
            docs = TextLoader(file_path, encoding="utf-8", autodetect_encoding=True).load()

        valid_docs = []
        for doc in docs:
            if "source_file" not in doc.metadata:
                doc.metadata["source_file"] = display_name
            if doc.page_content.strip():
                valid_docs.append(doc)
        return valid_docs
    except Exception as e:
        print(f"Error parsing {display_name}: {e}")
        return []

def _walk_and_parse_directory(dir_path, strip_root_folder=False):
    """Kisi bhi local directory ke saare subfolders aur files ko recursively parse karta hai."""
    all_docs = []
    for root, dirs, files in os.walk(dir_path):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for fname in files:
            full_path = os.path.join(root, fname)
            rel_path = os.path.relpath(full_path, dir_path)
            parts = rel_path.split(os.sep)
            if strip_root_folder and len(parts) > 1:
                display_name = "/".join(parts[1:])
            else:
                display_name = rel_path.replace("\\", "/")
            all_docs.extend(_parse_single_file(full_path, display_name))
    return all_docs

def load_from_local_folder(folder_path):
    """Local folder (jaise Desktop par downloaded dataset) se bina internet ke files load karta hai."""
    clean_path = folder_path.strip().strip('"').strip("'")
    if not os.path.isdir(clean_path):
        raise ValueError(f"Folder nahi mila: {clean_path}")
    
    all_docs = _walk_and_parse_directory(clean_path, strip_root_folder=False)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(all_docs)

def load_from_github_url(repo_url):
    """GitHub repository URL se ZIP download karke saari files aur DB ko index karta hai."""
    clean_url = repo_url.strip().rstrip("/")
    if clean_url.endswith(".git"):
        clean_url = clean_url[:-4]

    zip_data = None
    for branch in ["main", "master"]:
        zip_url = f"{clean_url}/archive/refs/heads/{branch}.zip"
        resp = requests.get(zip_url, timeout=30)
        if resp.status_code == 200:
            zip_data = resp.content
            break

    if not zip_data:
        raise ValueError("GitHub repo download nahi ho paya. Check karein ki repo public hai aur URL sahi hai.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
            zf.extractall(tmp_dir)
        all_docs = _walk_and_parse_directory(tmp_dir, strip_root_folder=True)

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(all_docs)

def load_and_split_files(uploaded_files):
    """Manual upload ki gayi files ko load aur split karta hai."""
    all_docs = []
    for file in uploaded_files:
        ext = os.path.splitext(file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(file.getvalue())
            tmp_path = tmp.name

        try:
            all_docs.extend(_parse_single_file(tmp_path, file.name))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(all_docs)