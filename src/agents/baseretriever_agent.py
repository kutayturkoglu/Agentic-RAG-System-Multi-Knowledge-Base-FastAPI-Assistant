"""
Module: BaseRetrieverAgent
--------------------------
Generic agent that performs retrieval-augmented generation (RAG)
over a single FAISS index.
"""

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts.chat import ChatPromptTemplate
from src.config.settings import EMBEDDING_MODEL, GROQ_API_KEY
import os

class BaseRetrieverAgent:
    def __init__(self,
                 name: str,
                 index_path: str,
                 llm_model: str):
        self.name = name
        self.index_path = index_path
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.db = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

        self.llm = ChatGroq(model=llm_model, api_key=GROQ_API_KEY)

        self.prompt = ChatPromptTemplate.from_template("""
        You are an expert in the {section} section of the FastAPI documentation.
        Use only the context provided. Be clear, concise, and factual.

        Context:
        {context}

        Question:
        {query}

        Answer:
        """)
    def run(self, query: str):
        results = self.db.similarity_search(query, k=3)
        context = "\n\n".join([r.page_content for r in results])
        response = self.llm.invoke(
            self.prompt.format_messages(section=self.name, context=context, query=query)
        )
        return response.content.strip()

