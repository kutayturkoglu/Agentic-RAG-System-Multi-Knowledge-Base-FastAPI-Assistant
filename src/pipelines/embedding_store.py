"""
Module: Embedding & FAISS Indexing
----------------------------------

This module handles the final stage of the RAG data pipeline:
converting summarized text documents into dense vector embeddings
and storing them in a FAISS (Facebook AI Similarity Search) index
for efficient semantic retrieval at query time.

Pipeline Stage:
    Raw HTML → Clean Text → Summarized Text → Chunked Text → **Embedded FAISS Index**

Features:
    • Uses `HuggingFaceEmbeddings` (default: all-MiniLM-L6-v2)
    • Stores embeddings locally in a persistent FAISS index
    • Supports reloading previously built FAISS indices
"""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from src.config.settings import EMBEDDING_MODEL, INDEX_DIR
import os

def create_faiss_index(docs_split, section_dir):
    """
        Convert documents to embeddings and store in FAISS.
    """
    os.makedirs(section_dir, exist_ok=True)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    db = FAISS.from_documents(docs_split, embeddings)
    db.save_local(str(section_dir))
    print(f"Saved FAISS index at {section_dir}")
    return db

def load_faiss_index():
    """
        Reload an existing FAISS index.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    db = FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)
    return db
