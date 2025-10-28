"""
Module: Web Scraping & Preprocessing
------------------------------------

This module handles the first stage of the RAG data pipeline:
loading, cleaning, and chunking FastAPI documentation pages
into structured `LangChain` Document objects.

It provides:
- HTML parsing and cleaning with BeautifulSoup
- URL scraping via LangChain's `WebBaseLoader`
- Recursive token-based text splitting using `tiktoken`

Output:
    A list of clean, structured, and chunked documents ready
    for embedding and FAISS indexing.

Typical usage:
    from src.pipelines.scraping import scrape_urls, split_documents
    docs = scrape_urls(urls)
    chunks = split_documents(docs)
"""

import re
from bs4 import BeautifulSoup
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def clean_html(raw_html: str)->str:
    """
        Clean HTML to extract meaningful and readable text.
        Removes scripts, styles, and normalized whitespace
    """
    soup =BeautifulSoup(raw_html, "html.parser")

    # Remove unwanted tags
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    
    # Extract text cleanly and normalize spaces
    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text) 
    return text.strip()

def scrape_urls(urls):
    """
        Load HTML pages and convert them into LangChain Documents.
    """
    docs = []
    for url in urls:
        loader = WebBaseLoader(url)
        raw_docs = loader.load()

        for d in raw_docs:
            if "text" in d.metadata:
                del d.metadata["text"]
            # Clean up text content
            d.page_content = clean_html(d.page_content)
            d.metadata["source"] = url
        docs.extend(raw_docs)
    return docs

def split_documents(docs):
    """
        Split the documents using tiktoken-based token splitter.
    """
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)