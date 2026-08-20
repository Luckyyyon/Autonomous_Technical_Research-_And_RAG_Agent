import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from src.config import (
    DOCS_DIR,
    CHROMA_DB_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    get_embeddings,
)

def load_documents_from_dir(docs_dir: str) -> List[Document]:
    """
    Scans docs_dir for .pdf, .txt, and .md files and loads them into LangChain Document objects.
    """
    documents = []
    docs_path = Path(docs_dir)

    if not docs_path.exists():
        os.makedirs(docs_path, exist_ok=True)
        return documents

    for file_path in docs_path.rglob("*"):
        if not file_path.is_file():
            continue

        ext = file_path.suffix.lower()
        try:
            if ext in [".txt", ".md"]:
                loader = TextLoader(str(file_path), encoding="utf-8")
                documents.extend(loader.load())
            elif ext == ".pdf":
                loader = PyPDFLoader(str(file_path))
                documents.extend(loader.load())
        except Exception as e:
            print(f"[Error] Failed to load {file_path}: {e}")

    return documents

def ingest_documents(docs_dir: str = DOCS_DIR, chroma_db_dir: str = CHROMA_DB_DIR) -> Chroma:
    """
    Loads files from docs_dir, splits texts into chunks, generates vector embeddings,
    and stores them persistently in ChromaDB at chroma_db_dir.
    """
    print(f"[*] Ingesting documents from: {docs_dir}")
    raw_docs = load_documents_from_dir(docs_dir)

    embeddings = get_embeddings()

    if not raw_docs:
        print("[!] No documents found to ingest.")
        vectorstore = Chroma(
            persist_directory=chroma_db_dir,
            embedding_function=embeddings
        )
        return vectorstore

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(raw_docs)
    print(f"[*] Loaded {len(raw_docs)} document(s) into {len(chunks)} text chunk(s).")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=chroma_db_dir
    )
    print(f"[+] Successfully persisted embeddings to ChromaDB at: {chroma_db_dir}")
    return vectorstore

def get_retriever(chroma_db_dir: str = CHROMA_DB_DIR, search_k: int = 3):
    """
    Initializes and returns a vector store retriever configured with search_type="similarity" and k=3.
    """
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=chroma_db_dir,
        embedding_function=embeddings
    )
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": search_k}
    )
