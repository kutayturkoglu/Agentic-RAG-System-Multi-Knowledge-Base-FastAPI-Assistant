"""
Module: WebSearchAgent
----------------------
Searches the web using DuckDuckGo and summarizes the results
with the Groq Llama 3.1 model.
"""

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_groq import ChatGroq
from src.config.settings import GROQ_API_KEY


class WebSearchAgent:
    """Searches the web for external or up-to-date information using ChatGroq."""

    def __init__(self, groq_api_key=GROQ_API_KEY):
        # Initialize DuckDuckGo search tool
        self.search_tool = DuckDuckGoSearchRun()

        # Initialize ChatGroq model
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=groq_api_key,
            temperature=0.3
        )

    def run(self, query: str):
        """Perform web search and summarize results."""
        try:
            # Retrieve raw web search results
            search_results = self.search_tool.run(query)

            # Summarize using ChatGroq
            prompt = f"""
                You are a factual summarizer assistant.
                Summarize the following web search results concisely and clearly for the question:
                '{query}'

                Search results:
                {search_results}

                Provide a short, factual paragraph.
            """

            summary = self.llm.invoke(prompt).content.strip()

            return f"**🌐 Web Search Summary**\n\n{summary}"

        except Exception as e:
            return f"Web agent error: {e}"
