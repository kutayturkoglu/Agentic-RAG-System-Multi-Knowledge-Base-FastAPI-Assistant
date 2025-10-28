"""
Pipeline: Build FastAPI RAG Knowledge Base
------------------------------------------

This script automates the full data ingestion pipeline for the FastAPI RAG assistant.
It performs the following steps:

1. Scrapes FastAPI documentation pages grouped by topic (URL_GROUPS).
2. Summarizes each page using Groq LLM to keep only the essential content.
3. Splits summaries into manageable text chunks for embedding.
4. Adds section metadata (e.g., "tutorial", "reference").
5. Creates and saves a FAISS vector index for later retrieval.

Usage:
    python -m src.pipelines.build_index

Requires:
    - `.env` with GROQ_API_KEY and URL_GROUPS
    - FAISS, HuggingFaceEmbeddings, and Groq LLM installed
"""

from src.pipelines.scraping import scrape_urls, split_documents
from src.pipelines.embedding_store import create_faiss_index
from src.config.settings import INDEX_DIR, URL_GROUPS
from src.pipelines.summarize import summarize_docs
import os

def main():
    print(f"Starting multi-knowledge-base index build...")
    for section, urls in URL_GROUPS.items():
        print(f"Building index for {section.upper()} ({len(urls)}) URLS")

        # Step 1: Scrape and clean
        docs = scrape_urls(urls)
        print(f"Collected {len(docs)} raw pages")

        # Step 2: Summarize
        docs = summarize_docs(docs)
        print(f"Summarized {len(docs)} pages")

        # Step 3: Split summarized text
        docs_split = split_documents(docs)
        print(f"Split into {len(docs_split)} chunks.")

        # Split 4: Add metadata
        for d in docs_split:
            d.metadata["section"] = section.lower()
            d.metadata["source"] = d.metadata.get("source", "unknown")

        # Step 5: Save one FAISS index per section
        section_dir = os.path.join(INDEX_DIR, section.lower())
        os.makedirs(section_dir, exist_ok=True)

        print(f"Saving FAISS index to {section_dir}")
        create_faiss_index(docs_split, section_dir)

        print(f"Finished {section.upper()} ({len(docs_split)}) chunks indexed")

    print("\n All sections completed")
    print(f"Indexes saved under: {INDEX_DIR}/<section>/\n")


if __name__ == "__main__":
    main()