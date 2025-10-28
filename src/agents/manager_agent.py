"""
Module: ManagerAgent – Multi-Agent Orchestration for FastAPI RAG
----------------------------------------------------------------

This agent coordinates all specialized retriever agents
(tutorial, reference, how-to, deployment, advanced, etc.)
and routes user queries to the correct one using a routing LLM.

Architecture:
    User → ManagerAgent
              ├── Router LLM (decides which sub-agent to use)
              ├── Calls the corresponding agent.run(query)
              └── Returns the final answer
"""

import os
from langchain_groq import ChatGroq
from langchain_core.prompts.chat import ChatPromptTemplate

# Import all retriever agents
from src.agents.main_agent import MainAgent
from src.agents.tutorial_agent import TutorialAgent
from src.agents.reference_agent import ReferenceAgent
from src.agents.howto_agent import HowToAgent
from src.agents.deployment_agent import DeploymentAgent
from src.agents.advanced_agent import AdvancedAgent
from src.agents.web_agent import WebSearchAgent

from src.config.settings import GROQ_API_KEY
class RoutingLLM:
    """
        Uses a lightweight Groq LLM to decide which agent to call.
    """

    def __init__(self,
                 model="llama-3.1-8b-instant",
                 groq_api_key=GROQ_API_KEY):
        self.router_llm = ChatGroq(model=model, groq_api_key=groq_api_key)
        self.prompt = ChatPromptTemplate.from_template("""
        You are a routing assistant for FastAPI documentation.
        You must decide which section best answers a user’s question.

        Possible agents:
        - main → general overview, project structure, release notes, people, community
        - tutorial → step-by-step guide, examples, learning basics, query/body/path params
        - reference → detailed API of FastAPI modules, classes, parameters, or methods
        - howto → configuration, troubleshooting, enabling features (CORS, logging, etc.)
        - deployment → running FastAPI on Docker, cloud, or production environments
        - advanced → async, middleware, security, WebSockets, events, GraphQL, settings
        - web → any question outside the context of the provided information about FastAPI.
                                                       
        Examples:
        Q: How can I configure CORS? → howto
        Q: How do I use WebSockets? → advanced
        Q: How do I define query parameters? → tutorial
        Q: What’s the purpose of RequestValidationError? → reference
        Q: How do I deploy FastAPI on AWS? → deployment
        Q: What are the main features of FastAPI? → main

        Decide the best matching agent for:
        {query}

        Answer ONLY with one word from:
        ["main", "tutorial", "reference", "howto", "deployment", "advanced", "web"]
        """)
    def route(self, query: str) -> str:
        """
            Return the name of the agent that should handle the query.
        """
        response = self.router_llm.invoke(self.prompt.format_messages(query=query))
        section = response.content.strip().lower()

        valid_sections = ["main", "tutorial", "reference", "howto", "deployment", "advanced", "web"]
        if section not in valid_sections:
            section = "main"
        
        return section
    
# -----------------------------
# Manager agent orchestration
# -----------------------------

class ManagerAgent:
    """
        Central orchestrator coordinating all retrieval agents.
    """

    def __init__(self,
                 groq_api_key=GROQ_API_KEY):
        self.router = RoutingLLM(groq_api_key=groq_api_key)
        self.agents = {
            "main": MainAgent(),
            "tutorial": TutorialAgent(),
            "reference": ReferenceAgent(),
            "howto": HowToAgent(),
            "deployment": DeploymentAgent(),
            "advanced": AdvancedAgent(),
            "web": WebSearchAgent(), 
        }
    def run(self, query: str):
        """Route query → delegate to correct agent → return response."""
        section = self.router.route(query)
        agent = self.agents.get(section)
        if agent is None:
            return f"No agent found for section '{section}'."
        
        try:
            answer = agent.run(query)
            return f"**[{section.upper()}]**\n\n{answer}"
        except Exception as e:
            return f"Error while running {section} agent: {e}"