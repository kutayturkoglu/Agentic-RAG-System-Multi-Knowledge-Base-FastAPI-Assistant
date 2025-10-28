"""
Module: LLM-Based Document Summarization
----------------------------------------

This module uses the Groq-hosted LLaMA 3.1 model to automatically
summarize large documentation pages before embedding.

Purpose:
    - Reduce redundant or low-signal text (menus, footers, boilerplate)
    - Produce concise, semantically dense summaries for vector search
    - Ensure summaries end cleanly without truncation or incomplete sentences

Pipeline Stage:
    Raw HTML → Clean Text → **Summarized Text** → Chunking → Embedding

Key Features:
    • Uses ChatGroq (LLaMA 3.1 8B Instant) for summarization
    • Enforces natural sentence completion
    • Processes documents iteratively with progress tracking (tqdm)
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os, tqdm, re
from src.config.settings import GROQ_API_KEY
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key = GROQ_API_KEY,
)

prompt = ChatPromptTemplate.from_template("""
You are a documentation summarizer.

Your task:
- Summarize the following FastAPI documentation into 10–15 concise, informative sentences.
- Cover main ideas, API concepts, and code examples.
- Do NOT include filler like “Here is the summary:” or “In conclusion”.
- End your summary naturally at a complete sentence. Never cut off mid-idea or mid-code-block.

Text:
{text}

Return ONLY the summary text.
""")

def summarize_docs(docs):
    summarized_docs = []
    for d in tqdm.tqdm(docs, desc="Summarizing docs"):
        text = d.page_content[:4000]  # safety limit
        summary = llm.invoke(prompt.format_messages(text=text)).content.strip()

        # --- continuation logic: if the last line looks cut off, fix it ---
        if not re.search(r"[.!?]```?$", summary.strip()):
            continuation_prompt = f"""
The following summary seems incomplete or ends mid-sentence:
---
{summary[-600:]}
---
Please continue and finish it naturally.
"""
            continuation = llm.invoke([("human", continuation_prompt)]).content.strip()
            summary = (summary + " " + continuation).strip()

        d.page_content = summary
        summarized_docs.append(d)
    return summarized_docs
