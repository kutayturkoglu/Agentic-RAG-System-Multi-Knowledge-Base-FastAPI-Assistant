from src.agents.baseretriever_agent import BaseRetrieverAgent
from src.config.settings import INDEX_DIR
import os

class MainAgent(BaseRetrieverAgent):
    def __init__(self):
        super().__init__(
            name="main",
            index_path=os.path.join(INDEX_DIR, "main"),
            llm_model="llama-3.1-8b-instant"
        )
